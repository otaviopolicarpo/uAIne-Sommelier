"""Avalia o uAIne com a OpenAI de verdade. Gasta centavos e leva cerca de 1 minuto.

Uso:  python tests/avaliar_busca.py [rodadas]

Cada conversa é uma lista de (pergunta, regra). A regra recebe as fichas dos vinhos
recomendados e os nomes já mostrados antes, e diz se a resposta serve. Achou um erro no app? Acrescente a conversa aqui.
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import RAG  # noqa: E402


def todos(regra):
    return lambda v, antes: bool(v) and all(regra(x) for x in v)


def do_pais(pais):
    return todos(lambda x: x["pais"] == pais)


def so(trecho):
    return lambda v, antes: len(v) == 1 and trecho in v[0]["nome"]


def nada(v, antes):
    return not v


def outro_frances(v, antes):
    """Mostra o que ainda não apareceu; se os dois já apareceram, não mostra nada."""
    faltam = {n for n in ("Ormes", "Duck") if not any(n in nome for nome in antes)}
    return {n for n in ("Ormes", "Duck") if any(n in x["nome"] for x in v)} == faltam


CONVERSAS = [
    [
        ("quero um vinho de primeira para o calor",
         lambda v, antes: any("Ormes" in x["nome"] for x in v) and all(x["cor"] != "tinto" for x in v)),
        ("algum francês?", lambda v, antes: len(v) == 2 and do_pais("França")(v, antes)),
        ("nenhum outro?", outro_frances),
        ("e o les ormes de vaugely?", so("Ormes")),
    ],
    [("quais vinhos portugueses você tem?", lambda v, antes: do_pais("Portugal")(v, antes) and len(v) == 3),
     ("alguma sugestão de vinho branco francês?", so("Ormes"))],
    [("um tinto até 60 reais para churrasco", todos(lambda x: x["cor"] == "tinto" and x["preco"] <= 60)),
     ("e um mais barato?", todos(lambda x: x["cor"] == "tinto" and x["preco"] < 50))],
    [("tem vinho espanhol?", nada)],
    [("tem algum combo?", todos(lambda x: x["is_combo"]))],
    [("qual o vinho mais caro da loja?", lambda v, antes: bool(v) and "Marchigue" in v[0]["nome"])],
    [("algo italiano pra acompanhar uma massa", do_pais("Itália"))],
    [("me vê um espumante pra brindar", todos(lambda x: x["tipo"] != "vinho")),
     ("tem rosé?", todos(lambda x: x["cor"] == "rosé"))],
    [("vinho chileno acima de 90 reais", todos(lambda x: x["pais"] == "Chile" and x["preco"] >= 90))],
    [("um vinho bom pra acompanhar salmão", todos(lambda x: "peixes" in x["harmonizacoes"])),
     ("prefiro argentino", do_pais("Argentina"))],
    [("queria um vinho australiano", nada),
     ("então um português tinto", so("Alma de Lisboa Tinto"))],
    [("oi, tudo bem?", nada), ("o que são taninos?", nada), ("legal! me indica um malbec", todos(lambda x: "Malbec" in x["uvas"]))],
    [("tem cabernet sauvignon?", todos(lambda x: any("Cabernet" in u for u in x["uvas"]))),
     ("o segundo é encorpado?", lambda v, antes: len(v) == 1 and v[0]["nome"] == antes[1]), ("obrigado!", nada)],
    [("vinho doce pra sobremesa", lambda v, antes: any(x["docura"] in ("doce", "suave") for x in v))],
    [("vou fazer uma pizza hoje, o que combina?", todos(lambda x: "pizzas" in x["harmonizacoes"]))],
    [("presente pro meu chefe, pode ser caro", lambda v, antes: bool(v) and max(x["preco"] for x in v) >= 90)],
    [("tem algum tannat?", lambda v, antes: not any(x["uvas"] for x in v))],
    [("me indica um vinho francês", do_pais("França")), ("o primeiro combina com o quê?", lambda v, antes: [x["nome"] for x in v] == antes[:1]),
     ("quanto custa?", lambda v, antes: bool(v) and all(x["nome"] in antes for x in v))],
    [("me indica um tinto", todos(lambda x: x["cor"] == "tinto")), ("agora um branco", todos(lambda x: x["cor"] == "branco"))],
]


def resumo(dados):
    nomes = "; ".join(f"{r['nome']} ({r['preco']}) <{r['link']}>" for r in dados["recomendacoes"])
    return dados["resposta"] + (f"\nRecomendei: {nomes}\n{dados['pergunta_followup']}" if nomes else "")


def conversar(chain, fichas, conversa):
    historico, mostrados, saida = [], [], []
    for pergunta, regra in conversa:
        entrada = {"pergunta": pergunta, "chat_history": list(historico), "vinhos_ja_mostrados": list(mostrados)}
        try:
            mensagem = chain.invoke(entrada)
        except Exception as e:  # uma falha não pode esconder o resultado das outras
            saida.append((pergunta, False, [], f"ERRO {type(e).__name__}: {e}", {}))
            break
        dados = json.loads(mensagem.content)
        vinhos = [fichas[r["link"]] for r in dados["recomendacoes"]]
        saida.append((pergunta, regra(vinhos, mostrados), [v["nome"] for v in vinhos], dados["resposta"],
                      mensagem.response_metadata["busca"]))
        historico += [{"role": "user", "content": pergunta}, {"role": "assistant", "content": resumo(dados)}]
        mostrados += [v["nome"] for v in vinhos if v["nome"] not in mostrados]
    return saida


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rodadas = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if not os.environ.get("OPENAI_API_KEY"):
        segredos = (RAIZ / ".streamlit" / "secrets.toml").read_text(encoding="utf-8")
        os.environ["OPENAI_API_KEY"] = re.search(r'^OPENAI_API_KEY\s*=\s*"([^"]+)"', segredos, re.M).group(1)
    os.environ["LANGSMITH_TRACING"] = "false"

    fichas = {}
    for d in RAG.carregar_documentos():
        vazia = {"pais": None, "cor": None, "tipo": None, "uvas": [], "harmonizacoes": [], "docura": None}
        fichas[d.metadata["source"]] = {**vazia, **d.metadata, **d.metadata["ficha"]}
    chain = RAG.create_rag_chain()
    with ThreadPoolExecutor(8) as executor:
        resultados = list(executor.map(lambda c: conversar(chain, fichas, c), CONVERSAS * rodadas))

    placar = {}
    for i, saida in enumerate(resultados):
        for j, (pergunta, ok, nomes, resposta, busca) in enumerate(saida):
            placar.setdefault((i % len(CONVERSAS), j, pergunta), []).append((ok, nomes, resposta, busca))
    for (_, _, pergunta), tentativas in placar.items():
        acertos = sum(t[0] for t in tentativas)
        ok, nomes, resposta, busca = next((t for t in tentativas if not t[0]), tentativas[0])
        print(f"{acertos}/{rodadas}  {pergunta}\n       {nomes or 'nenhum vinho'}\n       {resposta[:200]!r}")
        if not ok:
            print("       entendeu:", {c: v for c, v in busca.items() if v not in ([], None, False)})
    total = sum(len(t) for t in placar.values())
    certos = sum(t[0] for lista in placar.values() for t in lista)
    print(f"\n{certos} de {total} respostas certas")
    return 0 if certos == total else 1


if __name__ == "__main__":
    sys.exit(main())
