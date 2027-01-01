"""Gera o products_catalog.json a partir do site da Vila Vinhos.

Uso:  python scraper/scrape_catalog.py

Se algo der errado, o programa termina com código 1 e NÃO altera o catálogo atual.
"""

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

import fichas

SITE = "https://www.vilavinhos.com.br"
SITEMAP = f"{SITE}/sitemap.xml"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; catalog-sync/1.0)"}
INTERVALO = 10  # segundos entre requisições (Crawl-delay do robots.txt)
TENTATIVAS = 3
TIMEOUT = 30
MINIMO_PRODUTOS = 25  # menos que isso indica coleta incompleta
PROPORCAO_MINIMA = 0.7  # em relação ao catálogo anterior
SAIDA = Path(__file__).resolve().parent.parent / "products_catalog.json"


class ErroDeColeta(Exception):
    """Falha que impede confiar no resultado: o catálogo atual é mantido."""


class Cliente:
    def __init__(self, intervalo=INTERVALO):
        self.sessao = requests.Session()
        self.sessao.headers.update(HEADERS)
        self.intervalo = intervalo
        self._ultima = 0.0

    def baixar(self, url):
        """Conteúdo da página, ou None se ela não existir mais (404/410)."""
        for tentativa in range(1, TENTATIVAS + 1):
            # Espera cada vez mais a cada nova tentativa
            espera = self._ultima + self.intervalo * tentativa - time.monotonic()
            time.sleep(max(0, espera))
            self._ultima = time.monotonic()
            try:
                resposta = self.sessao.get(url, timeout=TIMEOUT)
            except requests.RequestException as e:
                erro = type(e).__name__
            else:
                if resposta.status_code == 200:
                    return resposta.content
                if resposta.status_code in (404, 410):
                    return None
                erro = f"HTTP {resposta.status_code}"
            print(f"  tentativa {tentativa}/{TENTATIVAS} falhou ({erro}): {url}", file=sys.stderr)
        raise ErroDeColeta(f"não consegui baixar {url} ({erro})")


def url_da_loja(url):
    partes = urlparse(url)
    return partes.scheme == "https" and partes.hostname in ("vilavinhos.com.br", "www.vilavinhos.com.br")


def _locs(xml):
    try:
        raiz = ET.fromstring(xml)
    except ET.ParseError as e:
        raise ErroDeColeta(f"sitemap inválido: {e}") from e
    return [e.text.strip() for e in raiz.iter() if e.tag.endswith("loc") and e.text]


def urls_de_produtos(cliente):
    indice = cliente.baixar(SITEMAP)
    if indice is None:
        raise ErroDeColeta("sitemap não encontrado")
    urls = set()
    for sitemap in _locs(indice):
        if not (url_da_loja(sitemap) and re.search(r"/sitemap/product-\d+\.xml$", sitemap)):
            continue
        conteudo = cliente.baixar(sitemap)
        if conteudo is None:
            raise ErroDeColeta(f"sitemap não encontrado: {sitemap}")
        urls.update(u for u in _locs(conteudo) if url_da_loja(u))
    if not urls:
        raise ErroDeColeta("nenhum produto no sitemap")
    return sorted(urls)


def limpar_texto(texto):
    linhas = (re.sub(r"[ \t\xa0]+", " ", linha).strip() for linha in texto.replace("\r", "\n").split("\n"))
    return "\n".join(linha for linha in linhas if linha)


def _descricao(soup):
    secao = soup.select_one("#descricao")
    texto = limpar_texto(secao.get_text()) if secao else ""
    if texto:
        return texto
    # Alguns combos não têm descrição: usa o resumo da página.
    meta = soup.select_one("meta[name=description]")
    resumo = limpar_texto(meta.get("content", "")) if meta else ""
    # Há resumos que citam o nome de outra loja; essas frases ficam de fora.
    frases = re.split(r"(?<=[.!?])\s+", resumo)
    return " ".join(f for f in frases if "adega comprar" not in f.lower())


def extrair_produto(html, url):
    """Devolve (produto, None) ou (None, motivo para ignorar a página)."""
    if isinstance(html, bytes):
        html = html.decode("utf-8", "replace")
    soup = BeautifulSoup(html, "html.parser")

    if not soup.body or "pagina-produto" not in soup.body.get("class", []):
        return None, "não é uma página de produto"

    # Só o bloco de compra do próprio produto: a página também traz preços de outros itens.
    compra = soup.select_one("div.principal div.acoes-produto")
    if compra is None:
        raise ErroDeColeta(f"o layout do site mudou (sem bloco de compra): {url}")

    classes = compra.get("class", [])
    marcador = compra.select_one("[itemprop=availability]")
    situacao = (marcador.get("content") or marcador.get("href") or "") if marcador else ""
    if "indisponivel" in classes or (situacao and not situacao.endswith("InStock")):
        return None, "indisponível"
    if not situacao and "disponivel" not in classes:
        raise ErroDeColeta(f"o layout do site mudou (sem disponibilidade): {url}")

    titulo = soup.select_one("h1.nome-produto")
    nome = " ".join(titulo.get_text().split()) if titulo else ""

    # data-sell-price é o preço normal; o itemprop="price" é o preço com desconto do Pix.
    valor = compra.select_one("[data-sell-price]")
    try:
        preco = float(valor["data-sell-price"])
    except (TypeError, ValueError):
        preco = None

    quantidade = compra.select_one("b.qtde_estoque")
    quantidade = quantidade.get_text().strip() if quantidade else ""
    estoque = int(quantidade) if quantidade.isdigit() else None

    linhas = [
        f"Nome: {nome}",
        _descricao(soup),
        f"Preço: R${preco:.2f}" if preco is not None else "",
        f"Estoque atual: {estoque}" if estoque is not None else "Disponibilidade: imediata",
    ]
    produto = {
        "source": url,
        "nome": nome,
        "preco": preco,
        "estoque": estoque,
        "disponivel": True,
        "is_combo": "combo" in f"{nome} {urlparse(url).path}".lower(),
        "page_content": "\n".join(linha for linha in linhas if linha),
    }
    return produto, None


def coletar(cliente):
    urls = urls_de_produtos(cliente)
    print(f"{len(urls)} produtos no sitemap", flush=True)
    produtos = []
    for i, url in enumerate(urls, 1):
        conteudo = cliente.baixar(url)
        if conteudo is None:
            produto, motivo = None, "página não existe mais"
        else:
            produto, motivo = extrair_produto(conteudo, url)
        if produto:
            produtos.append(produto)
            print(f"[{i}/{len(urls)}] {produto['nome']} | {produto['preco']} | estoque {produto['estoque']}", flush=True)
        else:
            print(f"[{i}/{len(urls)}] ignorado ({motivo}): {url}", flush=True)
    return produtos


def ler_anterior(caminho):
    """Produtos do catálogo atual, ou lista vazia se não der para ler."""
    try:
        with open(caminho, encoding="utf-8") as f:
            return list({item["source"]: item for item in json.load(f)}.values())
    except (OSError, ValueError, TypeError, KeyError):
        return []


def validar(produtos, anterior):
    """Lista os problemas que impedem publicar o catálogo."""
    problemas = []
    for p in produtos:
        if not p["nome"]:
            problemas.append(f"sem nome: {p['source']}")
        if p["preco"] is None or not p["preco"] > 0:
            problemas.append(f"sem preço válido: {p['source']}")
        if not url_da_loja(p["source"]):
            problemas.append(f"link fora da loja: {p['source']}")
    if len({p["source"] for p in produtos}) != len(produtos):
        problemas.append("há produtos repetidos")
    minimo = max(MINIMO_PRODUTOS, math.ceil(PROPORCAO_MINIMA * anterior))
    if len(produtos) < minimo:
        problemas.append(f"só {len(produtos)} produtos (mínimo {minimo}, catálogo anterior tinha {anterior})")
    return problemas


def gravar(produtos, caminho):
    """Grava num arquivo temporário e só então substitui o catálogo."""
    descritor, temporario = tempfile.mkstemp(dir=Path(caminho).parent, suffix=".tmp")
    try:
        with os.fdopen(descritor, "w", encoding="utf-8", newline="\n") as f:
            json.dump(produtos, f, indent=4, ensure_ascii=False)
            f.write("\n")
        os.replace(temporario, caminho)
    finally:
        if os.path.exists(temporario):
            os.remove(temporario)


def main(argumentos=None):
    parser = argparse.ArgumentParser(description="Atualiza o catálogo de vinhos.")
    parser.add_argument("--saida", type=Path, default=SAIDA)
    saida = parser.parse_args(argumentos).saida

    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8")

    try:
        produtos = coletar(Cliente())
    except ErroDeColeta as e:
        print(f"ERRO: {e}. O catálogo atual foi mantido.", file=sys.stderr)
        return 1

    anteriores = ler_anterior(saida)
    problemas = validar(produtos, len(anteriores))
    if problemas:
        print("ERRO: catálogo reprovado, o atual foi mantido.", file=sys.stderr)
        for problema in problemas:
            print(f"  - {problema}", file=sys.stderr)
        return 1

    fichas.completar(produtos, anteriores, os.environ.get("OPENAI_API_KEY"))
    gravar(produtos, saida)
    print(f"{len(produtos)} produtos salvos em {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
