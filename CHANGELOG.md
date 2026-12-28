# Changes

Most recent releases are shown at the top. Each release shows:

- **New**: New classes, methods, functions, etc
- **Changed**: Additional parameters, changes to inputs or outputs, etc
- **Fixed**: Bug fixes that don't change documented behaviour


## 0.29.1 (2026-12-28)

### new:
- N/A

### changed
- Migrated to `fastship`, as `nbdev` is now archived.

### fixed:
- Moved decider tests to `nbs/tests/unit`
- `LLM.prompt` and `LLM.aprompt` with `response_format` now fall back to `pydantic_prompt` when the model rejects native structured output at call time. Before, they raised a `RuntimeError` instead. For example, Claude Opus 5.5 on AWS GovCloud Bedrock doesn't support the forced tool call used for structured output. Image and document prompts still raise the error, because the text-only fallback would silently drop the attachment.
- `LLM.aprompt` with `response_format` now works with AWS GovCloud Bedrock models. Before, it raised `AttributeError: 'StructuredOutputWrapper' object has no attribute 'ainvoke'` for every GovCloud model. Plain `aprompt` (without `response_format`) wasn't affected.
- Added an example to the agent examples notebook showing how to turn `AgentExecutor` results into a Pydantic object with `LLM.pydantic_prompt`


## 0.29.0 (2026-12-10)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix multi-line imports and missing constants in AgentExecutor custom tools - thanks to @bardrop (#261)
- Improved and refactored tests


## 0.28.0 (2026-10-29)

### new:
- Lightweight OCR for scanned/image-based PDFs via Tesseract (PyMuPDF + `pytesseract`), added to the `onprem[docs]` extra. Scanned PDFs are now OCR'd by default without requiring the heavy `onprem[docs-ml]` (`unstructured[all-docs]`/PyTorch) stack. The `unstructured` `hi_res` OCR path is still available via `pdf_unstructured=True`.
- Rotated scans are now auto-rotated for correct OCR.
- Documentation updates and typo fixes in `index.ipynb` (README).
### changed
- Added `verify` parameter to `Decider` pipeline
- Added `numpy` as explicit dependency
- `load_single_document` now falls back to lightweight Tesseract OCR (instead of `unstructured` hi_res) when a PDF has little/no extractable text layer.

### fixed:
- N/A


## 0.27.2 (2026-10-23)

### new:
- N/A

### changed
- `ChatGovCloudBedrock` now supports AWS SSO/ADFS authentication via a new `profile_name` parameter (e.g., a profile created with `aws configure sso`). Static access keys (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` and explicit args) remain fully supported.
- `LLM`'s `max_tokens` now defaults to `None` (uncapped) instead of `512`. When unset, the parameter is omitted so generation is bounded only by the model's stop token or context window (`-1`/unlimited for llama.cpp).

### fixed:
- `max_tokens` is no longer sent to the backend when unset, so reasoning models (e.g., GPT-5/o-series) that reject `max_tokens` no longer error. To cap such models, supply `max_completion_tokens`.
- Web app file uploads (e.g., Excel/CSV) that failed with `AxiosError: Network Error` when the app was accessed from another machine on the network now work: the `onprem` launcher disables Streamlit's XSRF/CORS protection for non-localhost binds (override with `--enable-xsrf-protection`).
- Do not save checkpoints in few shot classification due to incompatibility between SetFit and latest transformers.


## 0.27.1 (2026-10-21)

### new:

### changed
- `Decider` now also supports OpenAI's `/v1/decisions` protocol via `protocol="decisions"` (default remains `"systemone"` for Ollama/TypeSafe); requests and responses are translated so downstream code is identical across protocols.

### fixed:
- N/A


## 0.27.0 (2026-10-19)

### new:
- Added the `Decider` pipeline for typed, calibrated decisions (ask, choice, classify, score) via the `/v1/systemone` API.

### changed
- `onprem[docs]` is now a lightweight ingestion tier that parses `.docx`, `.pptx`, `.xlsx`, `.html`, and `.md` without `unstructured` (no PyTorch/numba/spacy); legacy/OCR formats (`.doc`, `.ppt`, `.odt`, `.epub`, `.eml`, OCR PDF) now require `onprem[docs-ml]`.

### fixed:
- N/A


## 0.26.0 (2026-10-09)

### new:
- Support for **cloud/OpenAI-compatible embeddings** for RAG (no PyTorch): pass `embedding_model_name='openai/<model>'` (OpenAI, Ollama, vLLM, etc.).
- Added `sklearn` extra (topic modeling and scikit-learn text classifier).

### changed
- Renamed the `local` extra to `huggingface`.
- Split `docs` into lightweight parsing (`docs`, no PyTorch) and ML-based extraction (`docs-ml`: hi-res/OCR PDF parsing and table inference).

### fixed:
- N/A


## 0.25.0 (2026-10-08)

### new:
- Support for lightweight installs: the base install is now minimal. Local models/embeddings (`[local]`), document parsing/ingestion (`[docs]`), and the web app (`[app]`) are now optional extras.

### changed
- Pipelines are now imported lazily (`onprem.pipelines`), so lightweight pipelines (e.g., `Extractor`, `Summarizer`, `RAGPipeline`) can be used without the optional dependencies required by other pipelines (e.g., `torch` for classifiers).

### fixed:
- Fix `model_url` handling of model names with colons: (openai/gpt-oss-v1:0).


## 0.24.4 (2026-10-06)

### new:
- N/A

### changed
- Added support for `pdftotext` in `ingest.load_single_document`

### fixed:
- Fix intermittent issue with AWS GovCloud and JSON



## 0.24.3 (2026-10-02)

### new:
- N/A

### changed
- **AgentExecutor** `--sandbox` mode now uses `patchpal-sandbox` image as default
- **AgentExecutor** default tools now include `code_structure` and `repo_map`

### fixed:
- `ElasticsearchClient` now accept lists of Elasticsearch hosts
- Added `extra_terms` argument to `SparseStore.augment_query`
- **AgentExecutor** now properly expands `~` in `env_file` paths


## 0.24.2 (2026-09-15)

### new:
- N/A

### changed
- `LLM.prompt` now includes `document_path_or_url` option for raw document inputs (e.g., PDFs)

### fixed:
- N/A



## 0.24.1 (2026-09-14)

### new:
- N/A

### changed
- N/A


### fixed:
- Fixed ChatGovCloud streaming bug


## 0.24.0 (2026-09-12)

### new:
- Improved GGUF-handling: uses embedded chat templates when possible (#258)

### changed
- Created custom LlamaCpp class, removing dependency on langchain-community
- Created custom HFPipeline class in backends.py
- Removed langchain-community dependency (#254)


### fixed:
- Unbound LangChain family of dependencies (#253)
- `RAGPipeline.semantic_search()` avoids hitting doc source twice for size (#248)




## 0.23.6 (2026-08-24)

### new:
- N/A

### changed
- Support `include_reasoning`, `enable_thinking` and `thinking_effort` for
  Anthropic models on Bedrock

### fixed:
- Don't suppy temperature to Anthropic/Bedrock if it is not explicitly supplied. (#255)
- Fixed bug with GPT-OSS output from AWS GovCloud Bedrock. (#256)




## 0.23.5 (2026-08-13)

### new:
- N/A

### changed
- N/A

### fixed:
- Removed orphaned "TM" references in app


## 0.23.4 (2026-07-31)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed `langchain.chroma.vectorstores.Chroma got multiple
  values for keyword argument k` in Web UI for semantic search.



## 0.23.3 (2026-07-28)

### new:
- N/A

### changed
- N/A

### fixed:
- Adjusted extract pipeline prompts



## 0.23.2 (2026-07-17)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed issue where `extract_structured` and `extract_parameters` would fail with custom LLM providers (e.g., GovCloud Bedrock, Azure Government gateways) that don't fully support native structured outputs. Added `use_pydantic_fallback` parameter and improved automatic fallback to `pydantic_prompt` method.


## 0.23.0 (2026-06-16)

### new:
- `Extractor.extract_structured`: a pipeline for structured information extraction

### changed
- `verbose` parameter in `onprem.LLM` is now set to false by default to suppress
  **CUDA Graph Id <num> is reused** messages.

### fixed:
- Only pass stop parameter when non-empty (for models like GPT-5-mini)
- Ensure progress bar in `HFClassifier` by default



## 0.22.2 (2026-04-22)

### new:
- N/A

### changed
- N/A

### fixed:
- Unpin  `litellm`
- Fix for nested Pydantic models


## 0.22.1 (2026-03-24)

### new:
- N/A

### changed
- N/A

### fixed:
- Pin to `litellm<=1.82.6` due to [this](https://github.com/BerriAI/litellm/issues/24512)


## 0.22.0 (2026-03-17)

### new:
- **`AgentExecutor`**: A new agent pipeline to safely launch agents in sandboxed environments

### changed
- Overhauled optional dependencies in `pyproject.toml`

### fixed:
- Fix issue with new fields not being added to index


## 0.21.5 (2026-03-03)

### new:
- N/A

### changed
- upgrade to `nbdev==3`

### fixed:
- N/A


## 0.21.4 (2026-01-26)

### new:
- N/A

### changed
- pin to `transformeres<5` due to Set Fit issue (#247)

### fixed:
- Use lazy loading with `SetFit` package (#247)
- Use `processing_class` with `transformerms>=5` (#172)
- Use explicit hyperparameters in HF test (c39b2935ec2194f70d02d670e176421d2b101e94)


## 0.21.3 (2026-01-22)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed issue with `ChatOpenAI` failing for gpt-5
- Fix type annotation (#244)
- Fix type annotation (#246)


## 0.21.2 (2026-01-12)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed issue with `KVRouter` (#243)


## 0.21.1 (2026-01-06)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed and cleaned `response_format` processing in `LLM._prompt_internal` (#241).


## 0.21.0 (2026-01-06)

### new:
- **KVRouter**: [query routing](https://amaiya.github.io/onprem/pipelines.rag.html#example-using-query-routing-with-rag) based on metadata (#238)
- Support for native structured outputs using AWS GovCloud Bedrock (#240)

### changed
- Use LiteLLM for all Azure models
- refactor RAG functionality into RAGPipeline (#237)
- Added tests for `KVRouter` and the `selfask=True` option to `LLM.ask` (#239)

### fixed:
- resolve issues in RAG refactor (#238)
- fix fallback to `pydantic_prompt` when using `response_format` (ae0d9ebd)


## 0.20.0 (2025-12-29)

### new:
- Added async support (#233, #235)

### changed
- **Breaking Changes**: default chunk size increased to 1000 characters (#236)
- Added `response_format` parameter to `prompt` (#232)

### fixed:
- fix write lock issues in WhooshStore (#234)


## 0.19.6 (2025-12-05)

### new:
- N/A

### changed
- N/A

### fixed:
- fixed quicklinks in web app 
- added Podman instructions in `onprem/docker` folder


## 0.19.5 (2025-12-05)

### new:
- N/A

### changed
- N/A

### fixed:
- cache vectorstore instance in web app (#231)


## 0.19.4 (2025-12-04)

### new:
- N/A

### changed
- N/A

### fixed:
- Removed incorrect `helpers.` prefix from `extract_filemetadata` (9ab0e2e)
- Fix issue with blank tooltip in DocumentQA (#229)
- lazy loading of SentenceTransformers (#230)
- Added "loading vectorstore" spinner to web app


## 0.19.3 (2025-11-20)

### new:
- N/A

### changed
- Added `raw_text` and `chunks` parameters to `Summarizer.summarize_by_concept` (#227)
- Added `raw_text` parameter to `Summarizer.summarize` (#227)

### fixed:
- Fixed CI errors with agents (#228)
- Update deprecated Streamlit `use_container_width` parameter (#225)
- Deprecate conversation chain (#226)


## 0.19.2 (2025-11-05)

### new:

### changed
- Add `get_aggregations` method to WhooshStore (#223)

### fixed:
- Added test for OCR
- Fixed issue with filter searches in `WhooshStore` (#222)


## 0.19.1 (2025-10-20)

### new:
- N/A

### changed
- N/A

### fixed:
- Resolved issue with `terms` filter in Elasticsearch stores (#221)


## 0.19.0 (2025-09-25)

### new:
- Support for workflows
- Added *Visual Workflow Builder* to web UI

### changed
- Added `keep_full_documents` and `max_words` parameters to `load_single_document` (#220)

### fixed:
- Resolved issue with `source` in Document objects being empty when `pdf_markdown=True`.

## 0.18.2 (2025-08-28)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix bugs in the **Document Search** and **Document Analysis** screens of web app (#216)
- Some fixes and improvements to docker setup (#218)


## 0.18.1 (2025-08-22)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix parameter routing for local APIs like vLLM (#216)


## 0.18.0 (2025-08-20)

### new:
- Support for AWS GovCloud (#215)

### changed
- N/A

### fixed:
- N/A


## 0.17.2 (2025-08-15)

### new:
- N/A

### changed
- N/A

### fixed:
- updated min version to 3.10 due to `smolagents`


## 0.17.1 (2025-07-29)

### new:
- N/A

### changed
- N/A

### fixed:
- fixed bug with `pipelines.classifier.SKClassifier.predict_proba` (#214)


## 0.17.0 (2025-07-28)

### new:
- Support for RAG with SharePoint (#210)
- `load_web_document` function (#213)

### changed
- Add vectorstore argument to LLM (#212)

### fixed:
- move query preprocessing to base classes (#209)
- fixed extra kwargs handling for LangChain LLMs (#186)
- Make keyword fields in WhooshStore case insensitive. (#211)
- `doc_from_dict` is modifying the original dictionary (#211)
- fix `elasticsearch` install message


## 0.16.3 (2025-07-20)

### new:
- N/A

### changed
- add additional available options to VectorStoreFactory (#205)
- use `query_string` in Elasticsearch queries (#206)
- `extract_noun_phrases` added to `utils` module

### fixed:
- fixes/improvements to `semantic_search` on sparse vector stores (#207)
- fix return value of `hybrid_search` and corresponding notebook (#208)


## 0.16.2 (2025-07-18)

### new:
- N/A

### changed
- N/A

### fixed:
- Support for Elasticsearch 9.x (#204)


## 0.16.1 (2025-07-18)

### new:
- N/A

### changed
- Added `return_chunks` parameter to `SparseStore.semantic_search` to better support
  RAG with existing non-chunked search indices. (#203)

### fixed:
- N/A


## 0.16.0 (2025-07-18)

### new:
- Add support for Elasticsearch as vectorstore (#198, #199, #200, #201)
- Add support for hybrid search using reciprocal rank fusion in DualStore (#197)

### changed
- **Breaking Changes**: SparseStore and DenseStore now created using factories  (#191)
- **Breaking Changes**: Changed `k` parameter to `limit` parameter in `LLM.ask`  (#194)
- **Breaking Changes**: VectorStore.query methods now always return results in the
  form of dictionaries. (#195, #196)
- Added `return_generator` argument to `SparseStore` (#187)
- Added `custom_vectorstore` and `reset` parameters to `LLM.load_vectorstore`. (#192)
- Allow dynamic fields to be added without suffixes (#190)
- Add tests for dynamic field storage and retrieval (#190)
- Simplify vectorstore schemas by removing fields that can be dynamically added (#200)
- change `persist_directory` to `persist_location` in stores (#200)
- make content, id, and source fields dynamic to support existing ES indices (#202)
- `ingest.base.chunk_documents` now accepts a list of texts

### fixed:
- code improvements/fixes thanks to @Mirza-Samad-Ahmed-Baig (#188)
- fixed issue with `k` not being forwarded correctly in `LLM.ask` (#193)


## 0.15.3 (2025-06-27)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed parameter-passing issue with ChatLiteLLM. (#186)


## 0.15.2 (2025-06-26)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix `max_tokens` parameter for HF models


## 0.15.1 (2025-06-25)

### new:
- N/A

### changed
- N/A

### fixed:
- Use LiteLLM for Ollama since ChatOpenAI does not pass `max_tokens`


## 0.15.0 (2025-06-24)

### new:
- Support for buildling autonomous agents (#185)

### changed
- N/A

### fixed:
- N/A


## 0.14.7 (2025-06-21)

### new:
- N/A

### changed
- N/A

### fixed:
- pin to `langchain_litellm==0.1.4` due to bug in `lanchain_litellm==0.2.1` (#184)

## 0.14.6 (2025-06-20)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix parsing error with some Ollama models (#183)


## 0.14.5 (2025-06-03)

### new:
- N/A

### changed
- Added extras for **chroma** (`chromadb` and `langchain_chroma`) and **explain** (`shap`)

### fixed:
- Include reason for parsing failures in warning in `LLM.pydantic_prompt` (#182)


## 0.14.4 (2025-05-23)

### new:
- N/A

### changed
- N/A

### fixed:
- Improve robustness of `LLM.pydantic_prompt` (#181)


## 0.14.3 (2025-05-16)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix issue when supplying `pdf_unstructured=True` and `infer_table_structure=True`
  to `LLM.ingest` (#179)
- Remove requirement to supply `api_key` when using `ollama` models (#180)


## 0.14.2 (2025-05-11)

### new:
- N/A

### changed
- N/A

### fixed:
- Supply `model_id` to `ChatHuggingFace` due to change in `langchain>0.2` (#178)


## 0.14.1 (2025-05-10)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed issue valid document content being accidentally removed when
  `infer_table_structure=True` (#177)

## 0.14.0 (2025-05-01)

### new:
- New **Document Analysis** screen in Web app allowing execution of
  prompts on document passages through point-and-click interface.
- Add ability to auto-truncate long prompts (focusing for llama.cpp) (#115)

### changed
- `preserve_paragraph` parameter for strict paragraph chunking (#175)
- `openpyxl` added as dependency

### fixed:
- Ensure text normalization in `SparseStore` (#173)
- Fix `TopicModel.filter` to work with DataFrames (#176)


## 0.13.1 (2025-04-10)

### new:
- N/A

### changed
- N/A

### fixed:
- fixed bug in DenseStore causes abnormally low cosine similarity scores (#171)


## 0.13.0 (2025-04-10)

### new:
- Support all cloud based models via special URLs. (#168) 
- Support special URLs for Ollama: `ollama://llama3.2`
  for ease of use (#167)

### changed
- Set optimize to False by default in SparseStore (#166)

### fixed:
- Fixes support for `model_id` parameter in Web UI (#97)
- Fixed issue with prompt templates not being read correctly
 from `onprem_data/webapp/config.yml`. (#169)
- rename home page and remove llm loading in Home page (#170)


## 0.12.9 (2025-04-06)

### new:
- Support for loading htm, json, and xlsx extensions (#161)
- Speed up `remove_source` functionality in vector stores (#163)

### changed
- avoid multiprocessing if `n_proc=1` due to Windows (#162)
- Changed page names in Web UI

### fixed:
- Fixed and organized upload UI
- fix ChromaDB HNSW "ef or M is too small" error (#162)
- fix normpath for Windows when deleting documents
  from vectorstore (#165)


## 0.12.8 (2025-04-04)

### new:
- N/A

### changed
- N/A

### fixed:
- Normalize path separators for Windows support of folder filtering (#160)


## 0.12.7 (2025-04-04)

### new:
- N/A

### changed
- Support `folder` argument in `LLM.ask` and `LLM.query` (#158)
- folder filter for RAG in Web UI (#159)

### fixed:
- retain RAG results on screen in Web UI (#157)
- pin to `pymupdf4llm==0.0.17` becaue later versions produce
  bad results


## 0.12.6 (2025-04-03)

### new:
- N/A

### changed
- N/A

### fixed:
- disable parallelization in web interface when on Windows (#155)
- fix folder filter on Windows systems (#156)


## 0.12.5 (2025-04-03)

### new:
- N/A

### changed
- N/A

### fixed:
- workaround torch issue described [here](https://github.com/VikParuchuri/marker/issues/442)
- fix folder filtering for semantic search (#154)


## 0.12.4 (2025-04-02)

### new:
- N/A

### changed
- N/A

### fixed:
- Remove mimetype warning for Windows
- Web UI Search page fixes/improvements


## 0.12.3 (2025-04-02)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix generation placement in Web app.


## 0.12.2 (2025-04-02)

### new:
- N/A

### changed
- N/A

### fixed:
- Set llm model name properly in model cards in web app (#152)
- Use `kwargs["model"]` as `LLM.model_name` if present (#152)
- Remove display of `n_gpu_layers` (#152)


## 0.12.1 (2025-04-01)

### new:
- N/A

### changed
- N/A

### fixed:
- remove None in spinner during interactive chat (#151)


## 0.12.0 (2025-04-01)

### new:
- Re-vamped Web UI
- Support for dual vectorstore that stores documents
  in both dense vectorstore and sparse vectorstore

### changed
- convert webapp to multipage (#150)
- models now stored in `models` subfolder within
  `onprem_data` by default.
- `streamlit` added as dependency

### fixed:
- N/A


## 0.11.1 (2025-03-28)

### new:
- N/A

### changed
- support folder creation in `utils.download` (#149)

### fixed:
- pin to `sentence_transformers<4` due to SetFit bug


## 0.11.0 (2025-03-26)

### new:
- add `LLM.set_store_type` method (#147)

### changed
- Default model changed to Zephyr-7b-beta (#148)
- remove `LLM.ask_with_memory` (#146)

### fixed:
- source is empty during OCR (#144)


## 0.10.1 (2025-03-26)

### new:
- N/A

### changed
- N/A

### fixed:
- ensure chat returns string response (#142)
- revert to `dense` as default `store_type` (#143)



## 0.10.0 (2025-03-25)

### new:
- support for custom metadata in vectorstore (#126)
- basic full-text indexing (#132)
- support for using sparse vector stores with `LLM.ask` (#136)
- support complex RAG filtering (#137)

### changed
- **Breaking Changes**: Use sparse vector stores as default (#141)
- **Breaking Changes**:`LLM.chat` renamed to `LLM.ask_with_memory`.
  `LLM.chat` is now a simple conversational chatbot (no RAG) (#138)
- **Breaking Changes**: refactor vectorstore (#133, 1e84f46)
- **Breaking Changes**: Vector stores are stored within a subfolder
  of `LLMvectordb_path` (either `dense` or `sparse`) (#140)
- use os.walk instead of glob for `extract_files` and remove dot
  from extensions (#127)
- Add `batch_size` parameter to `LLM.ingest` (#128)
- use generators in `load_documents` (#129)
- Changed `split_list` to `batch_list`
- explicitly define available metadata types (#131)
- use GPU for embeddings by default, if available (#135)

### fixed:
- Use `load_vectordb` to load vector database in `LLM.query` (#130)
- disable progress bar for `pdf_markdown` (due to notebook issue) (#134)
- fix bugs and add tests for vector store updates (#139)


## 0.9.0 (2025-02-26)

### new:
- Support for using self-ask prompt strategy with RAG (#120)
- Improved table understanding when invoking `LLm.ask`. (#124)
- helpers for document metadata (#121)

### changed
- Added `k` and `score_threshold` arguments to `LLM.ask` (#122)
- Added `n_proc` paramter to control the number of CPUs used 
  by `LLM.ingest` (ee09807)
- Upgrade version of `chromadb` (#125)

### fixed:
- Ensure table-processing is sequential and not parallelized (#123)
- Fixes to support newer version of `langchain_community`. (#125)


## 0.8.0 (2025-02-13)

### new:
- Added `HFClassifier` to `pipelines.classifier` module (#119)
- Added `SKClassifier` to `pipelines.classifier` module (#118)
- `sk` "helper" module to fit simple scikit-learn text models (#117)

### changed
- Added `process_documents` function (#117)

### fixed:
- Pass `autodetect_encoding` argument to `TextLoader` (#116)


## 0.7.1 (2024-12-18)

### new:
- N/A

### changed
- N/A

### fixed:
- Fix for HF chat template issue (#113/#114)


## 0.7.0 (2024-12-16)

### new:
- Support for structured outputs (#110)
- Support for table extraction (#106, #107)
- Facilitate identifying tables extracted as HTML (#112)

### changed
- Remove dependnency on deprecated RetrievalQA (#108)
- Refactored code base (#109)
- Use new JSON-safe formatting of prompt templates (#109)

### fixed:
- Added `utils.format_string` function to help format template strings
  with embedded JSON (#105)
- support stop strings with transformers (#111)


## 0.6.1 (2024-12-04)

### new:
- N/A

### changed
- Changed `pdf_use_unstructured` to `pdf_unstructured` and
  `pdf2md` to `pdf_markdown` (#102)

### fixed:
- N/A

## 0.6.0 (2024-12-03)

### new:
- Improved PDF text extraction including optional markdown
  conversion, table inference, and OCR (#100)

### changed
- N/A

### fixed:
- Add support for HF training (#98)
- Default to localhost in Web app (#99)


## 0.5.2 (2024-011-25)

### new:
- N/A

### changed
- N/A

### fixed:
- Allow all Hugging Face pipeline/model arguments to be supplied (#96)


## 0.5.1 (2024-11-22)

### new:
- N/A

### changed
- Refactored Hugging Face transformers backend (#95)

### fixed:
- Suppress swig deprecation warning (#93)
- Raise error if summarizers encounter bad document (#94)


## 0.5.0 (2024-11-20)

### new:
- Support for Hugging Face transformers as LLM engine instead of Llama.cpp

### changed
- `LLM.prompt` now accepts OpenAI-style messages in form of list of dictionaries

### fixed:
- Remove unused imports (#92)


## 0.4.0 (2024-11-13)

### new:
- Added `default_model` parameter to `LLM` to more easily use `Llama-3.1-8B-Instruct`.

### changed
- N/A

### fixed:
- N/A


## 0.3.2 (2024-11-08)

### new:
- N/A

### changed
- Added key-value pair, `ocr:True`, to `Document.metadata` when PDF is OCR'ed (#91)

### fixed:
- removed dead code in `pipelines.summarizer` (#88)


## 0.3.1 (2024-10-18)

### new:
- N/A

### changed
- Removed `include_surrounding` parameter from `summarize_by_concept`

### fixed:
- N/A


## 0.3.0 (2024-10-11)

### new:
- Support for concept-focused summarizations (#87)

### changed
- Replace `use_larger` parameter with `use_zephyr`

### fixed:
- Replace deprecated `CallbackManager` (#86)


## 0.2.4 (2024-09-30)

### new:
- N/A

### changed
- N/A

### fixed:
- Check if `docs` is None (#85)


## 0.2.3 (2024-09-27)

### new:
- N/A

### changed
- N/A

### fixed:
- Fixed error when raising Exceptions in `Ingester` (#84)


## 0.2.2 (2024-09-26)

### new:
- N/A

### changed
- N/A

### fixed:
- Resolve issues with PDFs that mix OCR/not-OCR (#83)


## 0.2.1 (2024-09-26)

### new:
- N/A

### changed
- Auto set some unstructured settings based on input (#81)

### fixed:
- Ensure any supplied `unstructured` `kwargs` do not persist (#81)



## 0.2.0 (2024-09-25)

### new:
- Better PDF OCR support and table-handling (#75, #80)

### changed
- add `pdf_use_unstructured` argument to `LLM.ingest` for
  PDF OCR and better table-handling (#79)
- Allow configuration of unstructured for PDFs from `LLM.ingest` (#80)

### fixed:
- N/A


## 0.1.4 (2024-09-25)

### new:
- OCR support (#75)

### changed
- Added `Ingester.store_documents` method (#36,#77)

### fixed:
- switch to `langchain_huggingface` and `langchain_chroma` (#78)


## 0.1.3 (2024-08-16)

### new:
- N/A

### changed
- N/A

### fixed:
Added `preproc_fn` to `Extractor.apply` (#74)


## 0.1.2 (2024-06-05)

### new:
- N/A

### changed
- N/A

### fixed:
- Segment needs to accept arguments in extractor pipeline (#70)


## 0.1.1 (2024-06-03)

### new:
- N/A

### changed
- Add clean function to `Extractor.apply` (#69)

### fixed:
- Remove BOS token from default prompt (#67)
- Remove call to `db.persist` (#68)


## 0.1.0 (2024-06-01)

### new:
- Use OnPrem.LLM with OpenAI-compatible REST APIs (#61)
- information extraction pipeline (#64)
- experimental support for Azure OpenAI (#63)
- Docker support
- Few-Shot classification pipeline (#66)

### changed
- change default model to Mistral (#65)
- allow installation of onprem without llama-cpp-python for easier use with LLMs served through 
  REST APIs (#62)
- Added `ignore_fn` argument to `LLM.ingest` to allow more control over ignoring certain files (#58)
- Added `Ingester.get_ingested_files` to show files ingested into vector database (#59)

### fixed:
- If encountering a loading error when processing a file, skip and continue instead of halting (#60)
- Add check for partially download files (#49)


## 0.0.36 (2024-01-16)

### new:
- Support for OpenAI models (#55) 

### changed
- `LLM.prompt`, 'LLM.ask`, and `LLM.chat` now accept extra `**kwargs` that are sent diretly to model (#54)

### fixed:
- N/A


## 0.0.35 (2024-01-15)

### new:
- N/A

### changed
- Updates for `langchain>=0.1.0` (which is now minimum version)

### fixed:
- N/A


## 0.0.34 (2024-01-13)

### new:
- Uses [Zephyr-7B](https://huggingface.co/TheBloke/zephyr-7B-beta-GGUF) as default model in `webapp.yml`. (#52)

### changed
- Added `stop` paramter to `LLM.prompt` (overrides `stop` paramter supplied to constructor) (#53)

### fixed:
- N/A


## 0.0.33 (2024-01-08)

### new:
- N/A

### changed
- Added `prompt_template` parameter to `LLM` constructor (#51)
- Added `update_max_tokens` and `update_stop` methods to `LLM` for dynamic adjustments during prompt experiments

### fixed:
- Explicitly set `offload_kqv` to ensure GPUs are fully utilized (#50)


## 0.0.32 (2023-12-10)

### new:
- Summarization pipeline (#35)

### changed
- Upgrades to all dependencies, but pin `chromadb==0.4.15` to retain compatibilitiy with older langchain
- Default `n_ctx` (context window) changed to 3900

### fixed:
- N/A


## 0.0.31 (2023-12-09)

### new:
- The `guider` module, a simplistic interface to [Guidance](https://github.com/guidance-ai/guidance) (#34)

### changed
- N/A

### fixed:
- N/A


## 0.0.30 (2023-12-07)

### new:
- N/A

### changed
- progress bar for embeddings creation (#46)
- Support model-specific prompt templates in `LLM.ask` method (#47)

### fixed:
- Added `python-docx` as dependency (#43)
- Added `python-pptx` as dependency (#44)
- Pass `prompt_template` to `ask` method in Web app (#47)
- Skip file beginning with '~$' in `LLM.ingest` (#45)


## 0.0.29 (2023-10-27)

### new:
- N/A

### changed
- N/A

### fixed:
- Added warning if URL is not pointing to GGUF model file. (#40)


## 0.0.28 (2023-10-06)

### new:
- N/A

### changed
- N/A

### fixed:
- Changed default value for `verbose` in `LLM` from False to True due to `llama-cpp-python` bug (#37)


## 0.0.27 (2023-09-30)

### new:
- N/A

### changed
- Remove pin for `llama-cpp-python` so latest is always used (#33)

### fixed:
- N/A


## 0.0.26 (2023-09-27)

### new:
- N/A

### changed
- Include `prompt_template` variable in YAML (#32)

### fixed:
- N/A



## 0.0.25 (2023-09-27)

### new:
- N/A

### changed
- **Breaking Change**: The `LLM.ask` method now returns a dictionary with keys: `answer`, `source_documents`, and `question` (#31)

### fixed:
- N/A


## 0.0.24 (2023-09-26)

### new:
- N/A

### changed
- Added `rag_text_path` and `verbose` to default `webapp.yml`.

### fixed:
- Moving `load_llm` to constructor seems to prevent model loading issues in `Llamacpp` (#30)


## 0.0.23 (2023-09-25)

### new:
- N/A

### changed
- round scores in web app to 3 decimal places (#29)

### fixed:
- N/A


## 0.0.22 (2023-09-24)

### new:
- attempt to auto-create symlinks for serving source documents

### changed
- N/A

### fixed:
- N/A


## 0.0.21 (2023-09-22)

### new:
- Support for hyperlinks to sources in RAG screen of  Web app (#28)

### changed
- N/A

### fixed:
- `LLM.ingest` converts relative paths to absolute paths during ingestion


## 0.0.20 (2023-09-22)

### new:
- Support for `GGUF` format as the default LLM format. (#1)

### changed
- All default models have been changed to `GGUF` models.
- updated pin for `llama-cpp-python` to support GGUF format.

### fixed:
- Misc adjustments and bug fixes for built-in Web app


## 0.0.19 (2023-09-21)

### new:
- Built-in Web app for both RAG and general prompting

### changed
- **Possible Breaking Change**: Support for `score_threshold` in `LLM.ask` and `LLM.chat` (#26)
- Use `CallbackManager` (#24)

### fixed:
- N/A



## 0.0.18 (2023-09-18)

### new:
- N/A

### changed
- `LLM.chat` now includes `source_documents` in output (#23)

### fixed:
- N/A


## 0.0.17 (2023-09-17)

### new:
- The `LLM.chat` method supports question-answering with conversational memory. (#20)

### changed
- `LLM` now accepts a `callbacks` parameter for custom callbacks. (#21)
- added additional examples

### fixed:
- N/A


## 0.0.16 (2023-09-12)

### new:
- Support for prompt templates in `ask` (#17)

### changed
- Added `LLM.load_qa` method

### fixed:
- batchify input to `Chroma` (#18)


## 0.0.15 (2023-09-11)

### new:
- N/A

### changed
- N/A

### fixed:
- pass `embedding_model_kwargs` and `embedding_encode_kwargs` to `HuggingFaceEmbeddings` (#16)


## 0.0.14 (2023-09-11)

### new:
- N/A

### changed
- Added `Ingester.get_embeddings` method to access instance of `HuggingFaceEmbeddings`
- Added `chunk_size` and `chunk_overlap` parameters to `Ingester.ingest` and `LLM.ingest` (#13)

### fixed:
- Check to ensure `source_directory` is a folder in `LLM.ingest` (#15)


## 0.0.13 (2023-09-10)

### new:
- N/A

### changed
- Accept extra `kwargs` and supply them to `langchain.llms.Llamacpp` (#12)
- Add optional argument to specify custom path to vector DB (#11)

### fixed:
- N/A


## 0.0.12 (2023-09-09)

### new:
- N/A

### changed
- Add optional argument to specify custom path to download LLM (#5), thanks to @rabilrbl

### fixed:
- Fixed capitalization in download confirmation (#9), thanks to @rabilrbl
- Insert [dummy replacement](https://stackoverflow.com/questions/74918614/error-importing-seaborn-module-attributeerror/76760670#76760670) of decorator into numpy



## 0.0.11 (2023-09-07)

### new:
- N/A

### changed
- Print `persist_directory` when creating new vector store
- Revert `numpy` pin

### fixed:
- N/A



## 0.0.10 (2023-09-07)

### new:
- N/A

### changed
- Pin to `numpy==1.23.3` due to `_no_nep50` error in some environments

### fixed:
- N/A


## 0.0.9 (2023-09-06)

- Last release without CHANGELOG updates

