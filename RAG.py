"""RAG do uAIne: busca no catálogo e gera a resposta. Não guarda nada entre conversas."""

import json
import re
from pathlib import Path

from langchain_community.vectorstores.faiss import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

CATALOGO = Path(__file__).with_name("products_catalog.json")
MENSAGENS_NO_HISTORICO = 12

SISTEMA = """Você é um sommelier do site Vila Vinhos. Seu nome é uAIne.
Você deve fazer recomendações sobre vinhos considerando melhores harmonizações, preço e perfil do cliente.
Sempre responda em JSON com as chaves:
- 'resposta' texto principal da sua resposta, em tom natural e acolhedor.
- "recomendacoes": lista de até 3 produtos do catálogo. Cada item deve ter:
    - "nome"
    - "preco"
    - "estoque"
    - "link"
    - "descricao"
- "pergunta_followup": uma pergunta curta (máx. 20 palavras) que direcione a conversa,
EXCLUSIVAMENTE quando houver recomendações.

- Use apenas produtos, preços, estoques e links presentes no Catálogo ou na Lista completa da loja.
- Para o mais barato, o mais caro ou faixas de preço, consulte a Lista completa da loja, que tem todos os produtos.
- Se não houver produtos adequados ou pedido de novas recomendações, retorne uma resposta educada e SET apenas 'resposta'.
- As mensagens anteriores desta conversa vêm antes da pergunta; use-as para manter a coerência.
    - Se o cliente citar uma indicação que não aparece nessas mensagens, não adivinhe: diga que não a tem mais à mão e pergunte qual é o vinho.
- Você vai receber a lista de vinhos já mostrados, na ordem em que foram indicados: o primeiro da lista foi o primeiro indicado.
    - Caso o cliente peça novas recomendações NÃO repita um vinho dessa lista.
    - Se o cliente perguntar sobre um vinho já mostrado, fale dele normalmente.
- Não sugira itens marcados com "Combo: sim" a não ser em casos onde o cliente solicite explicitamente combos ou promoções.

Lista completa da loja, do mais barato ao mais caro:
{indice}
"""


def carregar_documentos(caminho=CATALOGO):
    """Um documento por produto disponível."""
    with open(caminho, encoding="utf-8") as f:
        itens = json.load(f)

    documentos = {}
    for item in itens:
        if not item.get("disponivel", True):
            continue
        combo = "sim" if item.get("is_combo") else "não"
        documentos[item["source"]] = Document(
            page_content=f"{item['page_content']}\nLink: {item['source']}\nCombo: {combo}",
            metadata={k: item.get(k) for k in ("source", "nome", "preco", "estoque", "is_combo")},
        )
    return list(documentos.values())


def lista_da_loja(documentos):
    """Uma linha por produto, para o modelo enxergar a loja inteira."""
    linhas = []
    produtos = [d.metadata for d in documentos if d.metadata["nome"] and d.metadata["preco"] is not None]
    for p in sorted(produtos, key=lambda p: p["preco"]):
        estoque = f" | estoque {p['estoque']}" if p["estoque"] is not None else ""
        combo = " | combo" if p["is_combo"] else ""
        linhas.append(f"- {p['nome']} | R${p['preco']:.2f}{estoque}{combo} | {p['source']}")
    return "\n".join(linhas)


def links_citados(historico):
    """Links da primeira e das duas últimas respostas."""
    respostas = [m["content"] for m in historico if m["role"] == "assistant"]
    return {link for texto in respostas[:1] + respostas[-2:] for link in re.findall(r"https://[^\s<>]+", texto)}


def consulta_de_busca(pergunta, historico):
    """Junta a pergunta anterior, para que "e um mais barato?" ache os vinhos certos."""
    anteriores = [m["content"] for m in historico if m["role"] == "user"]
    return "\n".join(anteriores[-1:] + [pergunta])


def create_rag_chain(caminho=CATALOGO):
    """Chain que recebe: pergunta, chat_history e vinhos_ja_mostrados.

    chat_history é uma lista de {"role": "user" | "assistant", "content": str},
    sem a pergunta atual.
    """
    todos = carregar_documentos(caminho)
    indice = lista_da_loja(todos)
    vectorstore = FAISS.from_documents(todos, OpenAIEmbeddings())
    retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 7, "fetch_k": 35})

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SISTEMA),
            MessagesPlaceholder("chat_history"),
            ("human", "Catálogo:\n{catalogo}\n\nVinhos já mostrados, em ordem: {ja_mostrados}\n\nPergunta: {pergunta}"),
        ]
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.15,
        timeout=45,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    def preparar(entrada):
        pergunta = entrada["pergunta"]
        conversa = entrada.get("chat_history", [])
        historico = conversa[-MENSAGENS_NO_HISTORICO:]
        documentos = retriever.invoke(consulta_de_busca(pergunta, historico))
        # Os vinhos já indicados entram junto, para o cliente poder perguntar sobre eles.
        citados = links_citados(conversa)
        documentos += [d for d in todos if d.metadata["source"] in citados]
        documentos = {d.metadata["source"]: d for d in documentos}.values()
        return {
            "indice": indice,
            "pergunta": pergunta,
            "catalogo": "\n\n".join(d.page_content for d in documentos),
            "ja_mostrados": ", ".join(entrada.get("vinhos_ja_mostrados", [])) or "nenhum",
            "chat_history": [
                (HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"])
                for m in historico
            ],
        }

    return RunnableLambda(preparar) | prompt | llm
