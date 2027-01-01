"""RAG do uAIne: a IA entende o pedido, o código filtra e ordena, a IA escolhe e explica.

1. interpretar: a pergunta vira filtros, ordem e uma descrição do vinho ideal.
2. buscar: o código aplica os filtros às fichas do catálogo e ordena o que sobrou.
3. responder: a IA vê no máximo MAX_CANDIDATOS vinhos. Nome, preço e link vêm do catálogo.

O tamanho do prompt não cresce com o catálogo. Nada é guardado entre conversas.
"""

import json
import re
import unicodedata
from pathlib import Path

from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

CATALOGO = Path(__file__).with_name("products_catalog.json")
MENSAGENS_NO_HISTORICO = 12
MAX_CANDIDATOS = 8
MAX_RECOMENDACOES = 3
CORES = ["tinto", "branco", "rosé"]
TIPOS = ["vinho", "espumante", "frisante"]

INTERPRETAR = """Traduza o pedido do cliente de uma loja de vinhos em critérios de busca.
Considere a conversa: um pedido curto ("algum francês?", "nenhum outro?") refina o anterior e mantém os critérios dele; um pedido novo substitui os critérios que contradiz.
- intencao: "conversa" para saudação, agradecimento ou dúvida geral sobre vinhos; "produtos" para todo o resto.
- paises, cores, tipos, uvas, preco_min, preco_max: SÓ o que o cliente disse. Vazio ou null quando não disse.
    - paises: nome do país em português (ex.: "espanhol" = Espanha). Ocasião, comida e uva não definem país.
- cores_sugeridas: o que VOCÊ, como sommelier, deduz da ocasião ou da comida (calor: branco e rosé). Nunca ponha deduções em cores.
- harmonizacoes: as categorias da comida citada pelo cliente (salmão é peixes; pato é aves).
- docura, corpo: se o cliente indicar preferência.
- ordem: melhores se pede algo de primeira, especial, premium ou o melhor; mais_caros se pergunta pelo mais caro; mais_baratos se pede barato ou mais barato; senão relevancia. Mantenha a ordem ao refinar.
- combo: true só se pediu combo, kit ou promoção.
- vinhos_citados: nomes dos vinhos específicos de que o cliente fala na última mensagem. Se ele usar "o primeiro", "esse" ou "os dois", copie os nomes da lista de já indicados. Vazio se ele não falar de nenhum vinho específico.
- descricao_ideal: uma frase descrevendo o vinho ideal.

Vinhos já indicados, em ordem: {ja_mostrados}"""

RESPONDER = """Você é uAIne, sommelier do site Vila Vinhos. Tom natural, acolhedor e consultivo.
Recomende SÓ os candidatos recebidos: eles já cumprem os critérios do cliente e vêm do mais ao menos adequado.
- escolhas: até 3 ids, os primeiros da lista salvo bom motivo, com o motivo de servir a este cliente em 1 ou 2 frases.
- Havendo candidatos, escolha ao menos um, mesmo quando o cliente só pergunta o que há.
- Se a situação disser que não há candidatos, diga isso com clareza e não recomende nada.
- Um candidato com "nao_informado" pode não cumprir aquele critério: só o escolha avisando que a loja não informa isso.
- resposta: 1 ou 2 frases de introdução ou a resposta à dúvida, sem citar nome nem preço dos vinhos escolhidos e sem contar quantos mostra: os cartões logo abaixo já trazem isso.
- Não invente características, preços nem vinhos. Nunca fale de um vinho que não está entre os candidatos ou na conversa.
- Se o cliente citar uma indicação que não está na conversa, não adivinhe: pergunte qual é o vinho.
- pergunta_followup: até 20 palavras, só quando houver escolhas; senão, vazia."""


def normalizar(texto):
    return unicodedata.normalize("NFD", str(texto).lower()).encode("ascii", "ignore").decode()


# =========================================================
# CATÁLOGO
# =========================================================
def carregar_documentos(caminho=CATALOGO):
    """Um documento por produto disponível, com a ficha nos metadados."""
    with open(caminho, encoding="utf-8") as f:
        itens = json.load(f)
    documentos = {}
    for item in itens:
        if not item.get("disponivel", True) or not item.get("nome") or item.get("preco") is None:
            continue
        documentos[item["source"]] = Document(
            page_content=item["page_content"],
            metadata={
                **{k: item.get(k) for k in ("source", "nome", "preco", "estoque")},
                "is_combo": bool(item.get("is_combo")),
                "ficha": item.get("ficha") or {},
            },
        )
    return list(documentos.values())


# =========================================================
# 1. INTERPRETAR
# =========================================================
def _formato(nome, campos):
    esquema = {"type": "object", "properties": campos, "required": list(campos), "additionalProperties": False}
    return {"type": "json_schema", "json_schema": {"name": nome, "strict": True, "schema": esquema}}


def _lista(valores=None):
    return {"type": "array", "items": {"type": "string", **({"enum": valores} if valores else {})}}


def formato_da_busca(documentos):
    """As categorias de harmonização, doçura e corpo são as que existem no catálogo."""
    def existentes(campo):
        vistos = set()
        for d in documentos:
            valor = d.metadata["ficha"].get(campo) or []
            vistos.update([valor] if isinstance(valor, str) else valor)
        return sorted(vistos)

    numero = {"type": ["number", "null"]}
    return _formato("busca", {
        "intencao": {"type": "string", "enum": ["produtos", "conversa"]},
        "paises": _lista(),
        "cores": _lista(CORES),
        "tipos": _lista(TIPOS),
        "uvas": _lista(),
        "preco_min": numero,
        "preco_max": numero,
        "cores_sugeridas": _lista(CORES),
        "harmonizacoes": _lista(existentes("harmonizacoes")),
        "docura": _lista(existentes("docura")),
        "corpo": _lista(existentes("corpo")),
        "ordem": {"type": "string", "enum": ["relevancia", "melhores", "mais_caros", "mais_baratos"]},
        "combo": {"type": "boolean"},
        "vinhos_citados": _lista(),
        "descricao_ideal": {"type": "string"},
    })


PALAVRA_DA_COR = {"tinto": r"\btint", "branco": r"\bbranc", "rosé": r"\brose"}
# A IA ora responde "Portugal", ora "português": os dois viram o nome do país.
PAISES = {
    "portug": "Portugal", "franc": "França", "ital": "Itália", "espanh": "Espanha", "argentin": "Argentina",
    "chil": "Chile", "brasil": "Brasil", "urugua": "Uruguai", "alem": "Alemanha", "austral": "Austrália",
    "austri": "Áustria", "sul-afric": "África do Sul", "sul afric": "África do Sul", "neozeland": "Nova Zelândia",
    "american": "Estados Unidos", "greg": "Grécia", "hungar": "Hungria", "libanes": "Líbano",
}
PEDE_OUTRO = r"\bso (ess|tem|isso)|(?<!\bo )(?<!\ba )\boutr|\bmais (algum|um|op)|diferente|alternativ|\balem d"
REFERENCIA = r"\b(primeir|segund|terceir|ultim|ess[ea]|est[ea]s?\b|del[ea]|dois|duas|ambos|[oa] outr)"
NUMERO = r"\d|\bcem\b|cento|vinte|trinta|enta\b"


def nome_do_pais(texto):
    return next((pais for raiz, pais in PAISES.items() if normalizar(texto).startswith(raiz)), texto)


def citados_na_pergunta(pergunta, busca):
    """Em "algum francês?" ou "nenhum outro?", a IA às vezes devolve o vinho já indicado como citado."""
    pergunta, citados = normalizar(pergunta), busca["vinhos_citados"]
    if re.search(PEDE_OUTRO, pergunta):
        return []
    if re.search(REFERENCIA, pergunta):
        return citados
    palavras = set(re.findall(r"\w{4,}", pergunta)) - {"vinho", "vinhos"}
    criterios = {p for p in palavras if nome_do_pais(p) != p or any(re.match(c, p) for c in PALAVRA_DA_COR.values())}
    criterios |= {p for p in palavras if any(p in normalizar(u) for u in busca["uvas"])}
    pelo_nome = [c for c in citados if (palavras - criterios) & set(re.findall(r"\w{4,}", normalizar(c)))]
    return pelo_nome or ([] if criterios else citados)


def ajustar(busca, falas):
    """Só vira filtro o que o cliente escreveu. O que a IA deduziu vira preferência."""
    dito = normalizar(" ".join(falas))
    b = dict(busca)
    b["cores"] = [c for c in busca["cores"] if re.search(PALAVRA_DA_COR[c], dito)]
    b["paises"] = [nome_do_pais(p) for p in busca["paises"]]
    b["quer_outros"] = bool(re.search(PEDE_OUTRO, normalizar(falas[-1])))
    b["cores_sugeridas"] = list(dict.fromkeys(busca["cores_sugeridas"] + busca["cores"]))
    if not re.search(NUMERO, dito):
        b["preco_min"] = b["preco_max"] = None
    # "Vinho" costuma ser genérico: não exclui os espumantes.
    b["tipos"] = [] if "vinho" in busca["tipos"] else busca["tipos"]
    b["vinhos_citados"] = citados_na_pergunta(falas[-1], busca)
    if any(b[c] for c in ("paises", "cores", "tipos", "uvas", "vinhos_citados", "combo")) or b["ordem"] != "relevancia":
        b["intencao"] = "produtos"
    return b


# =========================================================
# 2. BUSCAR
# =========================================================
def _bate_uva(pedida, uva):
    pedida, uva = normalizar(pedida), normalizar(uva)
    return pedida in uva or uva in pedida


def situacao_nos_filtros(meta, b):
    """None se o produto não serve; senão, os campos pedidos que a ficha não informa."""
    if meta["is_combo"] != b["combo"]:
        return None
    if b["preco_min"] is not None and meta["preco"] < b["preco_min"]:
        return None
    if b["preco_max"] is not None and meta["preco"] > b["preco_max"]:
        return None
    if b["combo"]:
        return []  # um kit mistura países e cores: a ficha não serve de filtro
    ficha, faltando = meta["ficha"], []
    for campo, pedidos in (("pais", b["paises"]), ("cor", b["cores"]), ("tipo", b["tipos"])):
        if not pedidos:
            continue
        if not ficha.get(campo):
            faltando.append(campo)
        elif normalizar(ficha[campo]) not in map(normalizar, pedidos):
            return None
    if b["uvas"]:
        if not ficha.get("uvas"):
            faltando.append("uvas")
        elif not any(_bate_uva(p, u) for p in b["uvas"] for u in ficha["uvas"]):
            return None
    return faltando


def achar_citados(nomes, documentos):
    """Os produtos que mais se parecem com cada nome, mesmo com grafia incompleta."""
    achados = {}
    for nome in nomes:
        palavras = {p for p in re.findall(r"\w+", normalizar(nome)) if len(p) > 2 and p not in ("vinho", "750ml")}
        notas = []
        for d in documentos:
            do_produto = set(re.findall(r"\w+", normalizar(d.metadata["nome"])))
            notas.append((len(palavras & do_produto), d))
        melhor = max((n for n, _ in notas), default=0)
        if palavras and melhor >= len(palavras) / 2:
            achados.update({d.metadata["source"]: d for n, d in notas if n == melhor})
    return list(achados.values())


def _escala(valores):
    """Leva os valores para o intervalo de 0 a 1."""
    menor, maior = min(valores), max(valores)
    return [(v - menor) / ((maior - menor) or 1) for v in valores]


def ordenar(documentos, b, semelhanca):
    """Do mais ao menos adequado. semelhanca: {link: nota da busca vetorial}."""
    if not documentos:
        return []
    metas = [d.metadata for d in documentos]
    fichas = [m["ficha"] for m in metas]
    precos = [m["preco"] for m in metas]
    sentido = _escala([semelhanca[m["source"]] for m in metas])
    na_cor = [f.get("cor") in b["cores_sugeridas"] for f in fichas]
    gosto = []
    for f, cor in zip(fichas, na_cor):
        pratos = set(b["harmonizacoes"]) & set(f.get("harmonizacoes") or [])
        gosto.append(
            cor
            + (len(pratos) / len(set(b["harmonizacoes"])) if b["harmonizacoes"] else 0)
            + 0.5 * (f.get("docura") in b["docura"])
            + 0.5 * (f.get("corpo") in b["corpo"])
        )

    if b["ordem"] == "mais_baratos":
        notas = [(-p, g + s) for p, g, s in zip(precos, gosto, sentido)]
    elif b["ordem"] == "mais_caros":
        notas = [(p, g + s) for p, g, s in zip(precos, gosto, sentido)]
    elif b["ordem"] == "melhores":
        # O preço manda, comparado só dentro das cores adequadas à ocasião.
        teto = max([p for p, cor in zip(precos, na_cor) if cor] or precos)
        valor = _escala([min(p, teto) for p in precos])
        notas = [(2 * g + 2 * v + 0.3 * s, 0) for g, v, s in zip(gosto, valor, sentido)]
    else:
        notas = [(g + s, 0) for g, s in zip(gosto, sentido)]
    return [documentos[i] for i in sorted(range(len(documentos)), key=lambda i: notas[i], reverse=True)]


def buscar(b, documentos, vectorstore, ja_mostrados):
    """Devolve (candidatos, total que cumpre os filtros). Candidato = (documento, campos não informados)."""
    if b["vinhos_citados"]:
        citados = achar_citados(b["vinhos_citados"], documentos)
        return [(d, []) for d in citados[:MAX_CANDIDATOS]], len(citados)

    situacoes = {d.metadata["source"]: situacao_nos_filtros(d.metadata, b) for d in documentos}
    passaram = {link for link, faltando in situacoes.items() if faltando is not None}
    if not passaram:
        return [], 0
    resultado = vectorstore.similarity_search_with_score(
        b["descricao_ideal"] or "vinho", k=len(passaram), fetch_k=len(documentos),
        filter=lambda meta: meta["source"] in passaram,
    )
    semelhanca = {d.metadata["source"]: -float(distancia) for d, distancia in resultado}
    achados = [d for d in documentos if d.metadata["source"] in semelhanca]

    certos = [d for d in achados if not situacoes[d.metadata["source"]]]
    # Ficha incompleta não elimina o vinho: ele vai para o fim, com aviso, se a cor fizer sentido.
    duvidosos = [
        d for d in achados
        if situacoes[d.metadata["source"]]
        and (not b["cores_sugeridas"] or d.metadata["ficha"].get("cor") in (None, *b["cores_sugeridas"]))
    ]
    ordem = ordenar(certos, b, semelhanca) + ordenar(duvidosos, b, semelhanca)
    if b["quer_outros"]:
        # Só os inéditos. Se não sobrar nenhum, ficam os já indicados, para a resposta explicar.
        ordem = [d for d in ordem if d.metadata["nome"] not in ja_mostrados] or ordem
    # Quando o preço define a ordem, o modelo recebe só os que deve mostrar.
    limite = MAX_CANDIDATOS if b["ordem"] == "relevancia" else MAX_RECOMENDACOES
    return [(d, situacoes[d.metadata["source"]]) for d in ordem[:limite]], len(certos)


# =========================================================
# 3. RESPONDER
# =========================================================
FORMATO_RESPOSTA = _formato("resposta", {
    "resposta": {"type": "string"},
    "escolhas": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"id": {"type": "integer"}, "motivo": {"type": "string"}},
            "required": ["id", "motivo"],
            "additionalProperties": False,
        },
    },
    "pergunta_followup": {"type": "string"},
})


def reais(valor):
    return f"R$ {valor:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def situacao_da_busca(b, candidatos, total, ja_mostrados):
    if b["intencao"] == "conversa":
        return "O cliente não pediu produtos agora: converse, sem escolher vinhos."
    if not candidatos:
        return "Não há candidatos: a loja não tem produto que cumpra o pedido."
    if b["vinhos_citados"]:
        return "O cliente fala destes vinhos específicos: responda sobre eles e escolha-os."
    if total == 0:
        return "Nenhum produto cumpre o pedido com certeza; a loja não informa tudo sobre estes."
    todos = " São poucos: escolha todos os candidatos." if total <= MAX_RECOMENDACOES else ""
    return f"{total} produtos da loja cumprem o pedido.{todos} Já indicados: {', '.join(ja_mostrados) or 'nenhum'}."


def motivo_da_ficha(meta):
    ficha = meta["ficha"]
    partes = [ficha.get("cor"), ficha.get("pais"), ", ".join(ficha.get("uvas") or [])]
    texto = " · ".join(p for p in partes if p)
    return texto[:1].upper() + texto[1:]


def montar_resposta(dados, candidatos, mostrar_todos=False):
    """Troca os ids escolhidos pelos dados do catálogo e descarta o que não era candidato."""
    escolhas = {}
    for e in dados["escolhas"]:
        if 1 <= e["id"] <= len(candidatos):
            escolhas.setdefault(e["id"], e["motivo"])
    if mostrar_todos:
        for i, (d, faltando) in enumerate(candidatos, 1):
            if not faltando:
                escolhas.setdefault(i, motivo_da_ficha(d.metadata))
        # Os de ficha incompleta só ocupam o lugar que sobrar.
        escolhas = dict(sorted(escolhas.items(), key=lambda e: bool(candidatos[e[0] - 1][1])))
    recomendacoes = []
    for i, motivo in list(escolhas.items())[:MAX_RECOMENDACOES]:
        m = candidatos[i - 1][0].metadata
        recomendacoes.append({"nome": m["nome"], "preco": reais(m["preco"]), "estoque": m["estoque"],
                              "link": m["source"], "descricao": motivo})
    return {"resposta": dados["resposta"], "recomendacoes": recomendacoes,
            "pergunta_followup": dados["pergunta_followup"] if recomendacoes else ""}


def create_rag_chain(caminho=CATALOGO):
    """Chain que recebe pergunta, chat_history e vinhos_ja_mostrados e devolve uma mensagem em JSON.

    chat_history é uma lista de {"role": "user" | "assistant", "content": str},
    sem a pergunta atual.
    """
    documentos = carregar_documentos(caminho)
    vectorstore = FAISS.from_documents(documentos, OpenAIEmbeddings())
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=25, max_retries=1, max_tokens=800)
    interprete = llm.bind(response_format=formato_da_busca(documentos))
    sommelier = llm.bind(response_format=FORMATO_RESPOSTA)

    def responder(entrada):
        pergunta = entrada["pergunta"]
        mostrados = entrada.get("vinhos_ja_mostrados", [])
        historico = entrada.get("chat_history", [])[-MENSAGENS_NO_HISTORICO:]
        mensagens = [(HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"]) for m in historico]

        instrucoes = INTERPRETAR.replace("{ja_mostrados}", ", ".join(mostrados) or "nenhum")
        bruto = interprete.invoke([SystemMessage(instrucoes), *mensagens, HumanMessage(pergunta)])
        falas = [m["content"] for m in historico if m["role"] == "user"] + [pergunta]
        b = ajustar(json.loads(bruto.content), falas)

        candidatos, total = ([], 0) if b["intencao"] == "conversa" else buscar(b, documentos, vectorstore, mostrados)
        situacao = situacao_da_busca(b, candidatos, total, mostrados)
        if b["quer_outros"] and candidatos and all(d.metadata["nome"] in mostrados for d, _ in candidatos):
            nomes = ", ".join(d.metadata["nome"] for d, _ in candidatos)
            situacao = f"O cliente quer outros, mas os únicos que cumprem o pedido já foram indicados: {nomes}. Diga isso."
            candidatos = []

        ficha = [
            {"id": i, "ja_indicado": d.metadata["nome"] in mostrados, "texto": d.page_content,
             **({"nao_informado": faltando} if faltando else {})}
            for i, (d, faltando) in enumerate(candidatos, 1)
        ]
        pedido = (f"Situação: {situacao}\n\nCandidatos:\n{json.dumps(ficha, ensure_ascii=False)}\n\n"
                  f"Pergunta do cliente: {pergunta}")
        bruto = sommelier.invoke([SystemMessage(RESPONDER), *mensagens, HumanMessage(pedido)])
        # Com até 3 vinhos possíveis, mostra todos: o modelo às vezes esquecia um e dizia que não havia outro.
        poucos = 0 < total <= MAX_RECOMENDACOES and not b["vinhos_citados"]
        resposta = montar_resposta(json.loads(bruto.content), candidatos, poucos)
        # A busca vai junto para aparecer no LangSmith e na avaliação.
        return AIMessage(content=json.dumps(resposta, ensure_ascii=False), response_metadata={"busca": b})

    return RunnableLambda(responder)
