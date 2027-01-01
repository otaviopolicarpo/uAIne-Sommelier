"""Testes do scraper, sem acesso à internet. Uso: python -m unittest discover -s tests"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scraper"))
import fichas  # noqa: E402
import scrape_catalog as sc  # noqa: E402

URL = f"{sc.SITE}/vinho-teste-750ml"


def pagina(nome="Vinho Teste 750ml", preco="51.70", quantidade="12", classe="disponivel",
           situacao="http://schema.org/InStock", descricao="Um vinho leve.", resumo="Resumo do vinho."):
    estoque = f'<b class="qtde_estoque">{quantidade}</b>' if quantidade else ""
    secao = f'<div class="tab-pane active" id="descricao"><p>{descricao}</p></div>' if descricao else ""
    return f"""<html><head><meta name="description" content="{resumo}"></head>
    <body class="pagina-produto produto-1">
      <div class="principal">
        <h1 class="nome-produto">{nome}</h1>
        <div class="acoes-produto {classe} SKU-1">
          <strong data-sell-price="{preco}">R$</strong>
          <meta itemprop="price" content="1.00"><meta itemprop="availability" content="{situacao}">
          {estoque}
        </div>
      </div>
      {secao}
      <div class="listagem-item"><div class="acoes-produto"><strong data-sell-price="999.00">x</strong></div></div>
    </body></html>"""


def produto(i):
    return {"source": f"{sc.SITE}/vinho-{i}", "nome": f"Vinho {i}", "preco": 10.0}


class ExtrairProduto(unittest.TestCase):
    def test_produto_normal_usa_preco_do_bloco_principal(self):
        p, motivo = sc.extrair_produto(pagina(), URL)
        self.assertIsNone(motivo)
        self.assertEqual((p["nome"], p["preco"], p["estoque"], p["is_combo"]), ("Vinho Teste 750ml", 51.70, 12, False))
        self.assertIn("Um vinho leve.", p["page_content"])
        self.assertIn("Preço: R$51.70", p["page_content"])
        self.assertIn("Estoque atual: 12", p["page_content"])

    def test_sem_quantidade_continua_no_catalogo(self):
        p, _ = sc.extrair_produto(pagina(quantidade=""), URL)
        self.assertIsNone(p["estoque"])
        self.assertIn("Disponibilidade: imediata", p["page_content"])

    def test_combo_sem_descricao_usa_nome_e_resumo(self):
        html = pagina(nome="Combo de Natal", descricao="", resumo="Três países num kit. Compre na Adega Comprar.")
        p, _ = sc.extrair_produto(html, f"{sc.SITE}/combo-de-natal")
        self.assertTrue(p["is_combo"])
        self.assertIn("Nome: Combo de Natal", p["page_content"])
        self.assertIn("Três países num kit.", p["page_content"])
        self.assertNotIn("Adega Comprar", p["page_content"])

    def test_indisponivel_e_ignorado(self):
        for html in (pagina(classe="indisponivel"), pagina(situacao="http://schema.org/OutOfStock")):
            self.assertEqual(sc.extrair_produto(html, URL), (None, "indisponível"))

    def test_pagina_que_nao_e_de_produto(self):
        p, motivo = sc.extrair_produto("<html><body class='pagina-inicial'></body></html>", URL)
        self.assertIsNone(p)
        self.assertEqual(motivo, "não é uma página de produto")

    def test_layout_mudou_interrompe(self):
        with self.assertRaises(sc.ErroDeColeta):
            sc.extrair_produto("<html><body class='pagina-produto'></body></html>", URL)


class Rede(unittest.TestCase):
    def cliente(self, *respostas):
        cliente = sc.Cliente(intervalo=0)
        cliente.sessao = mock.Mock()
        cliente.sessao.get.side_effect = respostas
        return cliente

    def test_404_devolve_none(self):
        self.assertIsNone(self.cliente(mock.Mock(status_code=404)).baixar(URL))

    def test_tenta_de_novo_e_recupera(self):
        cliente = self.cliente(requests.Timeout(), mock.Mock(status_code=200, content=b"ok"))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cliente.baixar(URL), b"ok")

    def test_desiste_depois_de_tres_falhas(self):
        cliente = self.cliente(*[mock.Mock(status_code=500)] * sc.TENTATIVAS)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(sc.ErroDeColeta):
            cliente.baixar(URL)


class Trava(unittest.TestCase):
    def test_catalogo_bom_passa(self):
        self.assertEqual(sc.validar([produto(i) for i in range(30)], anterior=30), [])

    def test_queda_brusca_reprova(self):
        self.assertTrue(sc.validar([produto(i) for i in range(26)], anterior=60))
        self.assertTrue(sc.validar([], anterior=0))

    def test_repetido_ou_sem_preco_reprova(self):
        produtos = [produto(i) for i in range(30)]
        self.assertTrue(sc.validar(produtos + [produto(0)], anterior=30))
        produtos[0]["preco"] = None
        self.assertTrue(sc.validar(produtos, anterior=30))

    def test_falha_nao_sobrescreve_o_catalogo(self):
        with tempfile.TemporaryDirectory() as pasta:
            saida = Path(pasta) / "catalogo.json"
            saida.write_text(json.dumps([produto(1)]), encoding="utf-8")
            antes = saida.read_bytes()
            for falha in (mock.patch.object(sc, "coletar", return_value=[]),
                          mock.patch.object(sc, "coletar", side_effect=sc.ErroDeColeta("x"))):
                with falha, contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(sc.main(["--saida", str(saida)]), 1)
                self.assertEqual(saida.read_bytes(), antes)
            self.assertEqual(list(Path(pasta).iterdir()), [saida])


FICHA = {"pais": "França", "cor": "tinto", "tipo": "vinho", "uvas": ["Syrah"], "docura": None, "corpo": None,
         "harmonizacoes": ["massas"]}


class Fichas(unittest.TestCase):
    def produto(self, descricao="Um Syrah leve.", preco="51.70"):
        return sc.extrair_produto(pagina(descricao=descricao, preco=preco), URL)[0]

    def completar(self, produto, anteriores, chave="chave", **gerar):
        with mock.patch.object(fichas, "gerar", **gerar) as falso, contextlib.redirect_stdout(io.StringIO()) as saida:
            fichas.completar([produto], anteriores, chave)
        return falso.call_count, saida.getvalue()

    def test_so_chama_a_ia_quando_o_texto_muda(self):
        antigo = self.produto()
        self.assertEqual(self.completar(antigo, [], return_value=FICHA)[0], 1)
        novo = self.produto(preco="99.00")
        self.assertEqual(self.completar(novo, [antigo], return_value=None)[0], 0)
        self.assertEqual(novo["ficha"], FICHA)
        self.assertEqual(self.completar(self.produto("Outro texto."), [antigo], return_value=FICHA)[0], 1)

    def test_falha_da_openai_mantem_a_ficha_antiga_e_tenta_de_novo_depois(self):
        antigo = self.produto()
        self.completar(antigo, [], return_value=FICHA)
        mudou = self.produto("Outro texto.")
        _, saida = self.completar(mudou, [antigo], side_effect=requests.Timeout())
        self.assertEqual(mudou["ficha"], FICHA)
        self.assertIn("fica para a próxima coleta", saida)
        self.assertEqual(self.completar(self.produto("Outro texto."), [mudou], return_value=FICHA)[0], 1)

    def test_sem_chave_nao_chama_a_ia(self):
        novo = self.produto()
        chamadas, saida = self.completar(novo, [], chave="", return_value=FICHA)
        self.assertEqual((chamadas, novo["ficha"]), (0, None))
        self.assertIn("AVISO", saida)

    def test_conferir_descarta_o_que_nao_esta_no_texto(self):
        bruta = {**FICHA, "uvas": ["Syrah", "Malbec"], "cor": "roxo", "harmonizacoes": ["massas", "gelo"]}
        limpa = fichas.conferir(bruta, "Um syrah leve")
        self.assertEqual((limpa["uvas"], limpa["cor"], limpa["harmonizacoes"]), (["Syrah"], None, ["massas"]))

    def test_avisa_quando_a_ficha_contradiz_o_nome(self):
        avisos = fichas.divergencias({"nome": "Vinho Rosé Malbec Argentino", "ficha": FICHA})
        self.assertEqual(len(avisos), 2)
        self.assertEqual(fichas.divergencias({"nome": "Vinho Tinto Francês", "ficha": FICHA}), [])


if __name__ == "__main__":
    unittest.main()
