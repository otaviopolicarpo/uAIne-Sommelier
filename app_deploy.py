import gc
import html
import json
import logging
import os
from urllib.parse import urlparse

import streamlit as st

from RAG import CATALOGO, create_rag_chain

# Limites por conversa: o app é público e cada pergunta consome saldo da OpenAI.
MAX_CARACTERES = 500
MAX_PERGUNTAS = 30
DOMINIOS_DA_LOJA = ("vilavinhos.com.br", "www.vilavinhos.com.br")

st.set_page_config(page_title="uAIne 🍷", page_icon="🍇")


# =========================================================
# CHAVES (Streamlit Cloud: Settings > Secrets)
# =========================================================
def segredo(nome):
    # load_if_toml_exists evita o aviso vermelho quando não há secrets.toml.
    if st.secrets.load_if_toml_exists() and nome in st.secrets:
        return st.secrets[nome]
    return os.environ.get(nome)


chave_openai = segredo("OPENAI_API_KEY")
if chave_openai:
    os.environ.setdefault("OPENAI_API_KEY", chave_openai)

# A variável antiga LANGCHAIN_TRACING faz o LangChain falhar em toda pergunta.
os.environ.pop("LANGCHAIN_TRACING", None)

# O tracing no LangSmith só liga quando há uma chave configurada.
chave_langsmith = segredo("LANGSMITH_API_KEY") or segredo("LANGCHAIN_API_KEY")
if chave_langsmith:
    os.environ.setdefault("LANGSMITH_API_KEY", chave_langsmith)
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", segredo("LANGSMITH_PROJECT") or "AdeguIA")


# =========================================================
# RESPOSTA DO MODELO
# =========================================================
def ler_resposta(bruto):
    dados = json.loads(bruto)
    if not isinstance(dados, dict):
        raise ValueError("a resposta do modelo não é um objeto JSON")
    itens = dados.get("recomendacoes")
    itens = itens if isinstance(itens, list) else []
    dados["recomendacoes"] = [i for i in itens if isinstance(i, dict)][:3]
    return dados


def resumo_para_modelo(dados):
    """Versão curta da resposta, guardada no histórico que volta para o modelo."""
    partes = [str(dados.get("resposta") or "")]
    nomes = [f"{i.get('nome')} ({i.get('preco')}) <{i.get('link')}>" for i in dados["recomendacoes"] if i.get("nome")]
    if nomes:
        partes.append("Recomendei: " + "; ".join(nomes))
        partes.append(str(dados.get("pergunta_followup") or ""))
    return "\n".join(p for p in partes if p)


# =========================================================
# CARTÕES (todo texto do modelo é escapado)
# =========================================================
def texto_seguro(valor):
    return html.escape(str(valor or "")).replace("\r", "").replace("\n", "<br>")


def link_seguro(url):
    """Só devolve links da própria loja."""
    try:
        partes = urlparse(str(url or ""))
    except ValueError:
        return None
    if partes.scheme == "https" and partes.hostname in DOMINIOS_DA_LOJA:
        return html.escape(str(url))
    return None


def render_response_html(dados):
    # Sem linhas em branco nem indentação, senão o Markdown quebra o HTML.
    estilo_texto = "font-family:sans-serif; font-size:16px; color:#333;"
    blocos = [f"<div style='{estilo_texto} margin:0 0 8px 0;'>🍷 {texto_seguro(dados.get('resposta'))}</div>"]

    for item in dados["recomendacoes"]:
        link = link_seguro(item.get("link"))
        botao = (
            f'<div style="margin-top:10px;"><a href="{link}" target="_blank" rel="noopener noreferrer" '
            'style="text-decoration:none; padding:7px 12px; border-radius:6px; background:#8A0303; '
            'color:#fff; font-weight:600;">🔗 Ver produto</a></div>'
            if link
            else ""
        )
        blocos.append(
            '<div style="border:1px solid #e6e6e6; padding:12px; border-radius:10px; margin:8px 0; background:#fafafa;">'
            '<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<div style="font-size:17px; font-weight:600; color:#333;">{texto_seguro(item.get("nome"))}</div>'
            f'<div style="font-size:15px; font-weight:700; color:#8A0303;">{texto_seguro(item.get("preco"))}</div>'
            "</div>"
            f'<div style="margin-top:8px; color:#444; line-height:1.4;">{texto_seguro(item.get("descricao"))}</div>'
            f"{botao}</div>"
        )

    if dados["recomendacoes"] and dados.get("pergunta_followup"):
        blocos.append(f"<div style='{estilo_texto} margin-top:10px;'>💬 {texto_seguro(dados['pergunta_followup'])}</div>")

    return "\n".join(blocos)


# =========================================================
# INIT
# =========================================================
st.title("🍷 uAIne – Sommelier Virtual da Vila Vinhos")
st.write("Pergunte sobre vinhos, harmonizações, ocasiões especiais e encontre a escolha certa do catálogo Vila Vinhos!")
st.caption("Confirme preço e disponibilidade na página do produto.")


# A chain é criada uma única vez e compartilhada entre os visitantes: recriá-la a cada
# visita refaz os embeddings do catálogo e gasta CPU (o Streamlit Cloud limita o app).
# Ela não guarda conversa; o histórico de cada visitante fica no session_state.
# A data do arquivo entra como parâmetro para o catálogo novo valer sem reiniciar o app.
@st.cache_resource(max_entries=1, show_spinner="Preparando o catálogo... 🍇")
def get_chain(data_do_catalogo):
    nova_chain = create_rag_chain()
    # O Streamlit roda uma coleta de lixo completa após cada interação. O freeze tira
    # dela as bibliotecas já carregadas, que são fixas, e economiza CPU.
    gc.collect()
    gc.freeze()
    return nova_chain


try:
    chain = get_chain(os.path.getmtime(CATALOGO))
except Exception:
    logging.exception("falha ao preparar o catálogo")
    st.error("O uAIne está indisponível no momento. Tente novamente em alguns minutos.")
    st.stop()

if "chat_history" not in st.session_state:
    # Cada item = { role, content } e, nas respostas, também { html }
    st.session_state.chat_history = []

# Lista, e não conjunto: a ordem diz qual vinho foi indicado primeiro.
if "vinhos_recomendados" not in st.session_state:
    st.session_state.vinhos_recomendados = []


# =========================================================
# HISTÓRICO NA TELA
# =========================================================
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            st.markdown(msg["html"], unsafe_allow_html=True)


# =========================================================
# USER INPUT
# =========================================================
perguntas_feitas = sum(m["role"] == "user" for m in st.session_state.chat_history)
no_limite = perguntas_feitas >= MAX_PERGUNTAS
if no_limite:
    st.info("Chegamos ao limite de perguntas desta conversa. Recarregue a página para começar outra.")

user_input = st.chat_input("Me pergunte algo sobre vinhos... 🍷", max_chars=MAX_CARACTERES, disabled=no_limite)

if user_input and not no_limite:
    historico = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat_history]
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        # O spinner e a resposta ocupam o mesmo espaço. Se a resposta ficasse abaixo do
        # spinner, ela mudaria de posição ao virar histórico e o Streamlit mostraria a
        # cópia antiga, esmaecida, durante a pergunta seguinte.
        espaco = st.empty()
        try:
            with espaco, st.spinner("Analisando catálogo Vila Vinho... 🍇"):
                resposta = chain.invoke(
                    {
                        "pergunta": user_input,
                        "vinhos_ja_mostrados": st.session_state.vinhos_recomendados.copy(),
                        "chat_history": historico,
                    }
                )
            dados = ler_resposta(resposta.content)
        except Exception:
            logging.exception("falha ao responder")
            espaco.error("Não consegui responder agora. Tente de novo em instantes.")
        else:
            cartoes = render_response_html(dados)
            espaco.markdown(cartoes, unsafe_allow_html=True)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": resumo_para_modelo(dados), "html": cartoes}
            )
            for item in dados["recomendacoes"]:
                nome = str(item.get("nome") or "")
                if nome and nome not in st.session_state.vinhos_recomendados:
                    st.session_state.vinhos_recomendados.append(nome)

        # O limite só aparece na próxima execução do script.
        if perguntas_feitas + 1 >= MAX_PERGUNTAS:
            st.caption("Essa foi a última pergunta desta conversa.")
