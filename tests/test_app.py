"""Testes do app e do RAG com a OpenAI simulada. Uso: python -m unittest discover -s tests"""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import streamlit as st
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import RAG  # noqa: E402

LOJA = "https://www.vilavinhos.com.br"


def item(i, **extra):
    base = {"source": f"{LOJA}/vinho-{i}", "nome": f"Vinho {i}", "preco": 10.0, "page_content": f"Vinho {i}"}
    return {**base, **extra}


def vinho(i, nome, preco, pais, cor, uvas=(), pratos=(), **extra):
    ficha = {"pais": pais, "cor": cor, "tipo": "vinho", "uvas": list(uvas), "docura": None, "corpo": None,
             "harmonizacoes": list(pratos)}
    return item(i, nome=nome, preco=preco, ficha=ficha, **extra)


ADEGA = [
    vinho(1, "Les Ormes De Valgely Branco", 94.4, "França", "branco", ["Muscat"]),
    vinho(2, "Suck My Duck Tinto", 109.0, "França", "tinto", ["Syrah", "Grenache"], ["massas"]),
    vinho(3, "Alma de Lisboa Branco", 55.9, "Portugal", "branco", ["Arinto"], ["peixes"]),
    vinho(4, "Alma de Lisboa Tinto", 55.9, "Portugal", "tinto", ["Syrah"], ["massas"]),
    vinho(5, "Mayos Brut Branco", 22.9, "Brasil", "branco"),
    vinho(6, "Marchigue Liebre Tinto", 176.3, "Chile", "tinto", ["Cabernet Sauvignon"], ["carnes vermelhas"]),
    vinho(7, "Combo Europa", 199.97, None, None, is_combo=True),
]

BUSCA_VAZIA = {
    "intencao": "produtos", "paises": [], "cores": [], "tipos": [], "uvas": [], "preco_min": None, "preco_max": None,
    "cores_sugeridas": [], "harmonizacoes": [], "docura": [], "corpo": [], "ordem": "relevancia", "combo": False,
    "vinhos_citados": [], "descricao_ideal": "um vinho",
}


class TesteRAG(unittest.TestCase):
    """A OpenAI é simulada: self.busca é o que a IA entendeu; self.escolhas, o que ela escolheu."""

    def setUp(self):
        pasta = tempfile.TemporaryDirectory()
        self.addCleanup(pasta.cleanup)
        self.catalogo = Path(pasta.name) / "catalogo.json"
        self.prompts = []
        self.busca = {}
        self.escolhas = [1, 2, 3]

        def modelo(mensagens, response_format):
            self.prompts.append(mensagens)
            if response_format["json_schema"]["name"] == "busca":
                return AIMessage(content=json.dumps({**BUSCA_VAZIA, **self.busca}))
            escolhas = [{"id": i, "motivo": f"motivo {i}"} for i in self.escolhas]
            return AIMessage(content=json.dumps({"resposta": "ok", "escolhas": escolhas, "pergunta_followup": "Mais?"}))

        for nome, falso in (("OpenAIEmbeddings", lambda *a, **k: DeterministicFakeEmbedding(size=16)),
                            ("ChatOpenAI", lambda *a, **k: RunnableLambda(modelo))):
            remendo = mock.patch.object(RAG, nome, falso)
            remendo.start()
            self.addCleanup(remendo.stop)
        self.usar(ADEGA)

    def usar(self, itens):
        self.catalogo.write_text(json.dumps(itens), encoding="utf-8")
        self.chain = RAG.create_rag_chain(self.catalogo)

    def perguntar(self, pergunta, mostrados=(), historico=(), **busca):
        self.busca = busca
        entrada = {"pergunta": pergunta, "vinhos_ja_mostrados": list(mostrados), "chat_history": list(historico)}
        return json.loads(self.chain.invoke(entrada).content)

    def nomes(self, *args, **busca):
        return [r["nome"] for r in self.perguntar(*args, **busca)["recomendacoes"]]

    def test_um_documento_por_produto_disponivel(self):
        self.catalogo.write_text(json.dumps([item(1), item(1), item(2), item(3, disponivel=False)]), encoding="utf-8")
        self.assertEqual(len(RAG.carregar_documentos(self.catalogo)), 2)

    def test_pais_filtra_e_combo_fica_de_fora(self):
        self.assertEqual(set(self.nomes("portugueses?", paises=["Portugal"])),
                         {"Alma de Lisboa Branco", "Alma de Lisboa Tinto"})
        self.assertEqual(self.nomes("branco francês?", paises=["França"], cores=["branco"]),
                         ["Les Ormes De Valgely Branco"])
        self.assertEqual(self.nomes("espanhol?", paises=["Espanha"]), [])
        self.assertIn("Não há candidatos", self.prompts[-1][-1].content)
        self.assertEqual(self.nomes("combo?", combo=True), ["Combo Europa"])

    def test_de_primeira_poe_os_mais_caros_da_cor_certa_na_frente(self):
        nomes = self.nomes("um de primeira para o calor", ordem="melhores", cores_sugeridas=["branco", "rosé"])
        self.assertEqual(nomes[:2], ["Les Ormes De Valgely Branco", "Alma de Lisboa Branco"])
        self.assertEqual(self.nomes("o mais caro?", ordem="mais_caros")[0], "Marchigue Liebre Tinto")
        self.assertEqual(self.nomes("o mais barato?", ordem="mais_baratos")[0], "Mayos Brut Branco")

    def test_deducao_da_ia_nao_vira_filtro(self):
        # Ninguém escreveu a cor nem um preço: a cor vira preferência e o preço é ignorado.
        nomes = self.nomes("algum francês para o calor?", paises=["França"], cores=["branco"], preco_max=50)
        self.assertEqual(nomes, ["Les Ormes De Valgely Branco", "Suck My Duck Tinto"])

    def test_nacionalidade_vira_pais(self):
        self.assertEqual(self.nomes("branco francês?", paises=["francês"], cores=["branco"]),
                         ["Les Ormes De Valgely Branco"])
        for dito, pais in (("portugueses", "Portugal"), ("Itália", "Itália"), ("australiano", "Austrália"),
                           ("austríaco", "Áustria"), ("Geórgia", "Geórgia")):
            self.assertEqual(RAG.nome_do_pais(dito), pais)

    def test_harmonizacao_ordena_sem_eliminar(self):
        nomes = self.nomes("para massa", paises=["França"], harmonizacoes=["massas"])
        self.assertEqual(nomes, ["Suck My Duck Tinto", "Les Ormes De Valgely Branco"])

    def test_uva_encontra_nome_parcial(self):
        self.assertEqual(self.nomes("cabernet", uvas=["Cabernet"])[0], "Marchigue Liebre Tinto")

    def test_ficha_incompleta_vai_para_o_fim_com_aviso(self):
        self.usar([item(9, nome="Misterioso"), *ADEGA])
        nomes = self.nomes("francês", paises=["França"])
        self.assertEqual(nomes[-1], "Misterioso")
        self.assertEqual(len(nomes), 3)
        self.assertIn('"nao_informado": ["pais"]', self.prompts[-1][-1].content)

    def test_pedir_outro_nao_esconde_o_que_existe(self):
        ormes, duck = "Les Ormes De Valgely Branco", "Suck My Duck Tinto"
        self.assertEqual(self.nomes("outro?", [ormes], paises=["França"]), [duck])
        self.assertEqual(self.nomes("outro?", [ormes, duck], paises=["França"]), [])
        self.assertIn("já foram indicados", self.prompts[-1][-1].content)
        self.assertIn(ormes, self.prompts[-1][-1].content)

    def test_vinho_citado_e_achado_com_grafia_diferente(self):
        self.assertEqual(self.nomes("e o les ormes de vaugely?", ["Les Ormes De Valgely Branco"],
                                    vinhos_citados=["les ormes de vaugely"]),
                         ["Les Ormes De Valgely Branco"])
        self.assertEqual(self.nomes("e o Romanée?", vinhos_citados=["Romanée Conti"]), [])

    def test_vinho_ja_indicado_nao_trava_a_busca(self):
        ormes, duck = "Les Ormes De Valgely Branco", "Suck My Duck Tinto"
        for pergunta, esperado in (("algum francês?", {ormes, duck}), ("nenhum outro?", {duck})):
            nomes = self.nomes(pergunta, [ormes], paises=["França"], vinhos_citados=[ormes])
            self.assertEqual(set(nomes), esperado, pergunta)
        self.assertEqual(self.nomes("e o les ormes?", [ormes, duck], vinhos_citados=[ormes, duck]), [ormes])
        for pergunta in ("o primeiro é doce?", "quanto custa?", "esse francês é bom?", "o les ormes é francês?"):
            nomes = self.nomes(pergunta, [ormes], paises=["França"], vinhos_citados=[ormes])
            self.assertEqual(nomes, [ormes], pergunta)

    def test_conversa_nao_recomenda(self):
        self.assertEqual(self.nomes("oi", intencao="conversa"), [])

    def test_poucos_vinhos_aparecem_todos_mesmo_se_a_ia_esquecer(self):
        self.escolhas = [1]
        resposta = self.perguntar("francês?", paises=["França"], cores_sugeridas=["branco"])
        self.assertEqual([r["descricao"] for r in resposta["recomendacoes"]],
                         ["motivo 1", "Tinto · França · Syrah, Grenache"])

    def test_cartao_usa_os_dados_do_catalogo_e_ignora_id_inventado(self):
        self.escolhas = [99, 1, 1]
        resposta = self.perguntar("o mais caro", ordem="mais_caros")
        self.assertEqual(resposta["recomendacoes"], [{
            "nome": "Marchigue Liebre Tinto", "preco": "R$ 176,30", "estoque": None,
            "link": f"{LOJA}/vinho-6", "descricao": "motivo 1"}])

    def test_prompt_nao_cresce_com_o_catalogo(self):
        self.usar([vinho(i, f"Rótulo {i}", 10.0 + i, "Chile", "tinto") for i in range(300)])
        self.perguntar("um chileno", paises=["Chile"])
        self.assertNotIn("Rótulo", self.prompts[-2][0].content)
        self.assertEqual(self.prompts[-1][-1].content.count('"id"'), RAG.MAX_CANDIDATOS)

    def test_historico_chega_limitado_e_sem_vazar(self):
        historico = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i}"} for i in range(30)]
        self.perguntar("atual", ["B", "A"], historico)
        for mensagens in self.prompts[-2:]:
            self.assertEqual([m.content for m in mensagens[1:-1]], [f"msg{i}" for i in range(18, 30)])
        self.assertIn("em ordem: B, A", self.prompts[-2][0].content)
        self.perguntar("outra pessoa")
        self.assertEqual([m.type for m in self.prompts[-1]], ["system", "human"])

    def test_catalogo_publicado_carrega(self):
        documentos = RAG.carregar_documentos()
        self.assertTrue(documentos)
        RAG.formato_da_busca(documentos)


class ChainFalsa:
    def __init__(self):
        self.entradas = []
        self.resposta = {"resposta": "Olá"}

    def invoke(self, entrada):
        self.entradas.append(entrada)
        if isinstance(self.resposta, Exception):
            raise self.resposta
        return AIMessage(content=json.dumps(self.resposta))


class TesteApp(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()
        self.chain = ChainFalsa()
        falso = types.ModuleType("RAG")
        falso.CATALOGO = RAIZ / "products_catalog.json"
        falso.create_rag_chain = lambda: self.chain
        for remendo in (mock.patch.dict(sys.modules, {"RAG": falso}), mock.patch.dict(os.environ)):
            remendo.start()
            self.addCleanup(remendo.stop)
        self.app = AppTest.from_file(str(RAIZ / "app_deploy.py"), default_timeout=60)
        self.app.run()

    def perguntar(self, texto):
        self.app.chat_input[0].set_value(texto).run()
        self.assertEqual(len(self.app.exception), 0)
        return "\n".join(m.value for m in self.app.markdown)

    def test_escapa_html_e_so_aceita_links_da_loja(self):
        self.chain.resposta = {
            "resposta": "<script>alert(1)</script>\n\nsegundo parágrafo",
            "recomendacoes": [
                {"nome": "<img src=x>", "preco": 41.9, "link": "javascript:alert(1)"},
                {"nome": "Bom", "link": f"{LOJA}/vinho-1"},
                {"nome": "Fora", "link": "https://vilavinhos.com.br.exemplo.com/x"},
            ],
            "pergunta_followup": "Algo mais?",
        }
        tela = self.perguntar("oi")
        self.assertNotIn("<script>", tela)
        self.assertNotIn("<img", tela)
        self.assertNotIn("javascript:", tela)
        self.assertNotIn("exemplo.com", tela)
        self.assertIn(f'href="{LOJA}/vinho-1"', tela)
        self.assertIn("<br><br>segundo parágrafo", tela)
        self.assertIn("Algo mais?", tela)

    def test_segunda_pergunta_leva_o_historico_sem_repetir_a_atual(self):
        self.chain.resposta = {"resposta": "Sugiro este", "recomendacoes": [{"nome": "Malbec", "preco": "R$ 51,70"}]}
        self.perguntar("um tinto")
        self.perguntar("mais barato")
        entrada = self.chain.entradas[-1]
        self.assertEqual(entrada["pergunta"], "mais barato")
        self.assertEqual(entrada["vinhos_ja_mostrados"], ["Malbec"])
        self.assertEqual([m["role"] for m in entrada["chat_history"]], ["user", "assistant"])
        self.assertIn("Recomendei: Malbec (R$ 51,70)", entrada["chat_history"][1]["content"])

    def test_resposta_nao_muda_de_posicao_ao_virar_historico(self):
        # Se mudar, o navegador mostra a resposta duplicada durante a pergunta seguinte.
        def posicoes():
            return [i for i, e in self.app.chat_message[1].children.items() if e.type == "markdown"]

        self.perguntar("um tinto")
        ao_responder = posicoes()
        self.perguntar("mais barato")
        self.assertEqual(ao_responder, [0])
        self.assertEqual(posicoes(), ao_responder)

    def test_falha_da_openai_vira_aviso_amigavel(self):
        self.chain.resposta = RuntimeError("insufficient_quota")
        with self.assertLogs(level="ERROR"):
            tela = self.perguntar("oi")
        self.assertEqual([e.value for e in self.app.error], ["Não consegui responder agora. Tente de novo em instantes."])
        self.assertNotIn("insufficient_quota", tela)

    def test_variavel_antiga_de_tracing_e_removida(self):
        os.environ["LANGCHAIN_TRACING"] = "true"
        self.app.run()
        self.assertNotIn("LANGCHAIN_TRACING", os.environ)

    def test_limite_de_perguntas(self):
        self.app.session_state["chat_history"] = [{"role": "user", "content": "x"}] * 30
        self.app.run()
        self.assertTrue(self.app.chat_input[0].disabled)
        self.assertEqual(len(self.app.info), 1)


if __name__ == "__main__":
    unittest.main()
