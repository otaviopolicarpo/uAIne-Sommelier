# uAIne

Sommelier virtual da Vila Vinhos: app em Streamlit que recomenda vinhos do catálogo da loja
(busca com FAISS e embeddings da OpenAI, respostas com `gpt-4o-mini`).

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

Rodam sem internet e sem chave. Instale antes os dois arquivos:
`pip install -r requirements.txt -r scraper/requirements.txt`.
