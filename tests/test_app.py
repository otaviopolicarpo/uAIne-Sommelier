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
    return {"source": f"{LOJA}/vinho-{i}", "page_content": f"Vinho {i}\nPreço: R$10.00", **extra}


class TesteRAG(unittest.TestCase):
    def setUp(self):
        pasta = tempfile.TemporaryDirectory()
        self.addCleanup(pasta.cleanup)
        self.catalogo = Path(pasta.name) / "catalogo.json"
        itens = [item(1), item(1), item(2, is_combo=True), item(3, disponivel=False)]
        self.catalogo.write_text(json.dumps(itens), encoding="utf-8")
        self.prompts = []

        def modelo(prompt):
            self.prompts.append(prompt.to_messages())
            return AIMessage(content='{"resposta": "ok"}')

        for nome, falso in (("OpenAIEmbeddings", lambda *a, **k: DeterministicFakeEmbedding(size=16)),
                            ("ChatOpenAI", lambda *a, **k: RunnableLambda(modelo))):
            remendo = mock.patch.object(RAG, nome, falso)
            remendo.start()
            self.addCleanup(remendo.stop)
        self.chain = RAG.create_rag_chain(self.catalogo)

    def test_um_documento_por_produto_disponivel(self):
        documentos = RAG.carregar_documentos(self.catalogo)
        self.assertEqual(len(documentos), 2)
        self.assertIn(f"Link: {LOJA}/vinho-2\nCombo: sim", documentos[1].page_content)

    def test_historico_chega_ao_modelo_limitado_e_sem_vazar(self):
        historico = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i}"} for i in range(30)]
        self.chain.invoke({"pergunta": "atual", "chat_history": historico, "vinhos_ja_mostrados": ["B", "A"]})
        mensagens = self.prompts[-1]
        self.assertEqual([m.content for m in mensagens[1:-1]], [f"msg{i}" for i in range(18, 30)])
        self.assertEqual([m.type for m in mensagens[1:3]], ["human", "ai"])
        self.assertIn("Vinhos já mostrados, em ordem: B, A\n\nPergunta: atual", mensagens[-1].content)
        self.assertIn("Vinho 1", mensagens[-1].content)

        self.chain.invoke({"pergunta": "outra pessoa", "chat_history": [], "vinhos_ja_mostrados": []})
        self.assertEqual([m.type for m in self.prompts[-1]], ["system", "human"])
        self.assertNotIn("msg", self.prompts[-1][-1].content)

    def test_modelo_ve_a_loja_toda_e_os_vinhos_ja_indicados(self):
        itens = [item(i, nome=f"Vinho {i}", preco=float(100 - i), estoque=i) for i in range(20)]
        self.catalogo.write_text(json.dumps(itens), encoding="utf-8")
        chain = RAG.create_rag_chain(self.catalogo)
        citados = " ".join(f"<{LOJA}/vinho-{i}>" for i in range(10))
        chain.invoke({"pergunta": "e o primeiro?", "chat_history": [{"role": "assistant", "content": citados}]})
        sistema, pergunta = self.prompts[-1][0].content, self.prompts[-1][-1].content
        lista = sistema.split("do mais barato ao mais caro:\n")[1].strip().split("\n")
        self.assertEqual(len(lista), 20)
        self.assertTrue(lista[0].startswith("- Vinho 19 | R$81.00 | estoque 19 |"))
        for i in range(10):
            self.assertEqual(pergunta.count(f"Link: {LOJA}/vinho-{i}\n"), 1)

    def test_busca_inclui_a_pergunta_anterior(self):
        historico = [{"role": "user", "content": "tinto para churrasco"}, {"role": "assistant", "content": "x"}]
        self.assertEqual(RAG.consulta_de_busca("um mais barato?", historico), "tinto para churrasco\num mais barato?")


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
