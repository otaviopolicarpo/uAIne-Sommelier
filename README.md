# uAIne

Sommelier virtual da Vila Vinhos: app em Streamlit que recomenda vinhos do catálogo da loja
(FAISS e embeddings da OpenAI, com `gpt-4o-mini`).

## Como a busca funciona

1. **A IA interpreta** a pergunta: país, cor, uva, preço, ordem ("de primeira", "mais barato").
2. **O código filtra** pelas fichas do catálogo e ordena com a busca vetorial, a harmonização e o preço.
3. **A IA escolhe** até 3 entre no máximo 8 vinhos e explica. Nome, preço e link vêm do catálogo.

Só vira filtro o que o cliente disse; o que a IA deduz ("calor" pede branco) apenas muda a ordem.
O tamanho do prompt não cresce com o catálogo.

## Rodar no seu computador

```bash
pip install -r requirements.txt
streamlit run app_deploy.py
```

A chave vai em `.streamlit/secrets.toml` (fora do Git):

```toml
OPENAI_API_KEY = "..."
# LANGSMITH_API_KEY = "..."  # opcional: liga o tracing
```

## Catálogo

O arquivo `products_catalog.json` é atualizado **toda segunda, às 4h**, pelo GitHub Actions.

Cada vinho tem uma **ficha** (país, cor, tipo, uvas, doçura, corpo, harmonizações), preenchida pelo
`gpt-4o-mini` a partir do nome e da descrição. Só vinhos novos ou com texto alterado passam pela IA.
As linhas `CONFERIR` no log da coleta mostram fichas incompletas ou que contradizem o nome.
Para isso, crie o secret `OPENAI_API_KEY_CATALOGO` em *Settings* > *Secrets and variables* > *Actions*,
de preferência com uma chave separada e limite de gasto. Sem ele, a coleta funciona e os vinhos
novos ficam sem ficha.

Se algo der errado, o catálogo anterior continua no ar e o GitHub avisa por e-mail.

- **Atualizar na hora** (após mudar preços): aba *Actions* > *Atualiza catálogo* > *Run workflow*.
- **Atualizar pelo computador:** `pip install -r scraper/requirements.txt` e
  `python scraper/scrape_catalog.py` (leva uns 7 minutos).
- **Coleta reprovada:** o log diz o motivo. Os limites estão no início de `scraper/scrape_catalog.py`.
- O GitHub desliga agendamentos de repositórios públicos após 60 dias sem atividade.
  Se isso acontecer, reative na aba *Actions*.

A publicação usa uma chave de deploy (secret `CATALOGO_DEPLOY_KEY`), com acesso só a este
repositório.

## Trocar a chave da OpenAI

1. Crie a chave nova em <https://platform.openai.com/api-keys>.
2. No Streamlit Cloud, em *Settings* > *Secrets*, substitua `OPENAI_API_KEY`.
3. Faça uma pergunta no app para confirmar.
4. Só então revogue a antiga.

## Testes

```bash
python -m unittest discover -s tests
```

Rodam sem internet e sem chave. Para avaliar as respostas com a OpenAI de verdade (centavos, cerca
de 1 minuto): `python tests/avaliar_busca.py`. Achou uma resposta ruim? Acrescente a conversa lá.
 Instale antes os dois arquivos:
`pip install -r requirements.txt -r scraper/requirements.txt`.
