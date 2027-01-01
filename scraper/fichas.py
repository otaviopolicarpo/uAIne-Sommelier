"""Ficha de cada vinho (país, cor, uvas...), preenchida por IA a partir do nome e da descrição.

Só chama a OpenAI para produto novo ou com texto alterado; os demais reaproveitam a ficha
que já está no catálogo. Sem chave, ou se a OpenAI falhar, o catálogo sai do mesmo jeito.
"""

import hashlib
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import requests

MODELO = "gpt-4o-mini"
URL_API = "https://api.openai.com/v1/chat/completions"
VERSAO = 1  # aumente ao mudar os campos ou as instruções: refaz todas as fichas

CORES = ["tinto", "branco", "rosé"]
TIPOS = ["vinho", "espumante", "frisante"]
DOCURAS = ["seco", "meio seco", "suave", "doce"]
CORPOS = ["leve", "médio", "encorpado"]
HARMONIZACOES = [
    "carnes vermelhas", "churrasco", "carne suína", "aves", "peixes", "frutos do mar", "massas", "pizzas",
    "risotos", "queijos", "embutidos", "entradas e petiscos", "saladas", "comida asiática",
    "pratos condimentados", "sobremesas",
]


def _um_de(valores):
    return {"anyOf": [{"type": "string", "enum": valores}, {"type": "null"}]}


CAMPOS = {
    "pais": {"type": ["string", "null"]},
    "cor": _um_de(CORES),
    "tipo": _um_de(TIPOS),
    "uvas": {"type": "array", "items": {"type": "string"}},
    "docura": _um_de(DOCURAS),
    "corpo": _um_de(CORPOS),
    "harmonizacoes": {"type": "array", "items": {"type": "string", "enum": HARMONIZACOES}},
}
FORMATO = {
    "type": "json_schema",
    "json_schema": {
        "name": "ficha",
        "strict": True,
        "schema": {"type": "object", "properties": CAMPOS, "required": list(CAMPOS), "additionalProperties": False},
    },
}
INSTRUCOES = """Preencha a ficha de um produto de uma loja de vinhos usando o nome e a descrição.
- pais: país de origem do vinho, em português (ex.: França). Regiões conhecidas indicam o país.
- cor: pelo texto; se ele não disser, pela uva (Malbec sem outra indicação é tinto).
- tipo: frisante para frizzante; espumante só se for espumante.
- uvas: todas as uvas citadas, inclusive as que só aparecem no nome do produto (ex.: Garganega), com a grafia usual (ex.: Cabernet Sauvignon). Lista vazia se não houver.
- docura e corpo: só se o texto indicar.
- harmonizacoes: as categorias que correspondem às comidas citadas no texto (pato é aves; salmão é peixes).
  Lista vazia se o texto não citar comida.
Não invente: sem indicação, use null ou lista vazia. Kits com vários vinhos diferentes têm pais e cor null."""


def normalizar(texto):
    return unicodedata.normalize("NFD", str(texto).lower()).encode("ascii", "ignore").decode()


def texto_do_produto(produto):
    """Nome e descrição, sem preço e estoque, que mudam a cada venda."""
    linhas = produto.get("page_content", "").split("\n")
    return "\n".join(x for x in linhas if not re.match(r"(Preço: R\$|Estoque atual: |Disponibilidade: )", x))


def impressao(produto):
    return hashlib.sha256(f"{VERSAO}\n{texto_do_produto(produto)}".encode()).hexdigest()[:16]


def conferir(ficha, texto):
    """Mantém só valores válidos e uvas que estão mesmo no texto."""
    def lista(valores):
        return list(dict.fromkeys(v.strip() for v in valores if isinstance(v, str) and v.strip()))

    alvo = normalizar(texto)
    limpa = {
        "pais": str(ficha["pais"]).strip() or None if ficha["pais"] else None,
        "uvas": [u for u in lista(ficha["uvas"]) if normalizar(u) in alvo],
        "harmonizacoes": [h for h in lista(ficha["harmonizacoes"]) if h in HARMONIZACOES],
    }
    for campo, validos in (("cor", CORES), ("tipo", TIPOS), ("docura", DOCURAS), ("corpo", CORPOS)):
        limpa[campo] = ficha[campo] if ficha[campo] in validos else None
    return {campo: limpa[campo] for campo in CAMPOS}


def gerar(produto, chave):
    texto = texto_do_produto(produto)
    resposta = requests.post(
        URL_API,
        headers={"Authorization": f"Bearer {chave}"},
        json={
            "model": MODELO,
            "temperature": 0,
            "messages": [{"role": "system", "content": INSTRUCOES}, {"role": "user", "content": texto}],
            "response_format": FORMATO,
        },
        timeout=60,
    )
    resposta.raise_for_status()
    return conferir(json.loads(resposta.json()["choices"][0]["message"]["content"]), texto)


PISTAS_PAIS = {"Brasil": "brasil", "Portugal": "portug", "França": "franc[ae]", "Itália": "itali",
               "Argentina": "argentin", "Chile": "chile", "Espanha": "espanh", "Uruguai": "urugua"}
PISTAS_COR = {"tinto": r"\btinto", "branco": r"\bbranco", "rosé": r"\brose\b"}


def divergencias(produto):
    """Compara a ficha com as palavras do nome do produto. Serve de aviso, não corrige nada."""
    ficha, nome, avisos = produto.get("ficha") or {}, normalizar(produto["nome"]), []
    for campo, pistas in (("pais", PISTAS_PAIS), ("cor", PISTAS_COR)):
        vistas = [valor for valor, pista in pistas.items() if re.search(pista, nome)]
        if len(vistas) == 1 and ficha.get(campo) != vistas[0]:
            avisos.append(f"{campo} na ficha é {ficha.get(campo)}, mas o nome indica {vistas[0]}")
    return avisos


def completar(produtos, anteriores, chave):
    """Põe a ficha em cada produto. Nunca interrompe a coleta."""
    antigos = {p.get("source"): p for p in anteriores if isinstance(p, dict)}
    pendentes = []
    for p in produtos:
        antigo = antigos.get(p["source"], {})
        p["ficha"], p["ficha_hash"] = antigo.get("ficha"), antigo.get("ficha_hash")
        if p["ficha"] is None or p["ficha_hash"] != impressao(p):
            pendentes.append(p)

    def tentar(p):
        try:
            return gerar(p, chave), None
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as e:
            return None, type(e).__name__

    if pendentes and not chave:
        print(f"AVISO: {len(pendentes)} fichas pendentes, mas não há OPENAI_API_KEY.")
    elif pendentes:
        with ThreadPoolExecutor(4) as executor:
            resultados = list(executor.map(tentar, pendentes))
        for p, (ficha, erro) in zip(pendentes, resultados):
            if ficha:
                p["ficha"], p["ficha_hash"] = ficha, impressao(p)
            else:
                print(f"AVISO: ficha não gerada ({erro}), fica para a próxima coleta: {p['nome']}")
    for p in produtos:
        if p["ficha"] and not p["is_combo"]:
            vazios = [c for c in ("pais", "cor", "tipo", "uvas") if not p["ficha"][c]]
            avisos = divergencias(p) + ([f"sem {', '.join(vazios)}"] if vazios else [])
            if avisos:
                print(f"CONFERIR: {p['nome']}: {'; '.join(avisos)}")
