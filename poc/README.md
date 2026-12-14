# PoC: MLflow dev → staging → prod + GenAI (Databricks Free Edition)

> **Empieza por aquí:** [`learn/mlflow_step_by_step`](learn/mlflow_step_by_step.py) explica MLflow paso a paso siguiendo tu propio flujo (feature table → pipeline de Spark → MLflow), con cada concepto explicado antes del código. Cuando lo tengas claro, sigue con los notebooks de abajo.

Caso de energía: predecir si un **transformador** fallará en los próximos 30 días a partir de sus sensores, y un **asistente de mantenimiento** (RAG) que responde con los manuales.

Probado en local de principio a fin (MLflow 3.18, con Spark y Databricks simulados): entrenar, gate, promover dev→staging→prod con aprobación, inferencia, incidente y rollback. El notebook GenAI se probó con un LLM simulado. Los jueces LLM y las llamadas al modelo solo funcionan dentro de Databricks.

## Cómo importarlo

1. En Databricks: **Workspace → tu carpeta → ⋮ → Import → File**, y sube los 8 ficheros de `notebooks/` a la **misma carpeta** (el `%run ./common` los necesita juntos). Al ser ficheros `.py` con cabecera `# Databricks notebook source`, Databricks los abre como notebooks.
2. Usa **serverless** como compute (es el único en Free Edition).
3. Cada notebook empieza con `%pip install` + reinicio de Python. Es normal que tarde unos segundos.

## Orden de ejecución (los parámetros se cambian en los widgets de arriba del notebook)

| Paso | Notebook | Widgets | Qué pasa |
|---|---|---|---|
| 1 | `00_setup` | — | Crea los schemas `dev`, `staging`, `prod` y sus datos |
| 2 | `01_train` | env=dev | Entrena y registra v1 en `workspace.dev.transformer_failure` como `@challenger` |
| 3 | `02_validate_and_promote` | env=dev | No hay champion → v1 pasa a `@champion` |
| 4 | `01_train` | env=dev, n_estimators=5 | Un modelo más débil: v2 `@challenger` |
| 5 | `02_validate_and_promote` | env=dev | El gate lo **rechaza** (o lo acepta si empata): mira por qué |
| 6 | `03_promote_across_envs` | from_env=dev | Copia el champion de dev a staging como `@challenger` |
| 7 | `02_validate_and_promote` | env=staging | Gate en staging con datos de staging → `@champion` |
| 8 | `03_promote_across_envs` | from_env=staging, approved_by=(vacío) | **Falla a propósito**: prod exige aprobación humana |
| 9 | `03_promote_across_envs` | from_env=staging, approved_by=Jhonny | Copia a prod con tags de aprobación |
| 10 | `02_validate_and_promote` | env=prod | Verifica la aprobación y mueve `@champion` en prod |
| 11 | `04_batch_inference` | — | Puntúa lecturas nuevas con `@champion` y guarda `model_version` |
| 12 | `05_incident_drift_rollback` | — | Drift por ola de calor (PSI), un modelo malo llega a prod y **rollback** en un comando |
| 13 | `04_batch_inference` | — | Comprueba que vuelve a usar la versión buena |
| 14 | `06_genai_rag_eval` | llm_endpoint | RAG con tracing, Prompt Registry, `mlflow.genai.evaluate` y promoción del prompt |
| 15 | `07_genai_agent_tools_deploy` | llm_endpoint, embedding_endpoint | Agente real (`ResponsesAgent` en `agent.py`) con tools: Vector Search sobre los manuales y una función SQL de Unity Catalog; registro en UC, champion vs challenger y `agents.deploy()` |

Después de cada paso, abre **Catalog → workspace → (schema) → Models** y mira versiones, aliases y tags. Y en **Experiments** mira los runs y, en el 06, la pestaña **Traces**.

## Los comandos, uno a uno (lo que tienes que saber escribir)

| # | Comando | Para qué |
|---|---|---|
| 1 | `mlflow.set_registry_uri("databricks-uc")` | Usar Unity Catalog como registro de modelos |
| 2 | `mlflow.set_experiment(path)` | Agrupar runs |
| 3 | `with mlflow.start_run():` | Abrir un run |
| 4 | `mlflow.log_params / log_metrics / set_tags` | Reproducibilidad (incluye versión Delta de los datos) |
| 5 | `infer_signature(X, y)` | Esquema de entrada/salida (obligatorio en UC) |
| 6 | `mlflow.sklearn.log_model(..., registered_model_name=...)` | Guardar el modelo y crear versión en UC |
| 7 | `client.set_registered_model_alias(name, "challenger", v)` | Apuntar un alias a una versión |
| 8 | `client.get_model_version_by_alias(name, "champion")` | Saber qué versión hay detrás de un alias |
| 9 | `mlflow.models.evaluate(model_uri, data, targets, model_type)` | Métricas estándar para el quality gate |
| 10 | `client.set_model_version_tag(name, v, k, val)` | Trazabilidad: gate, aprobación, champion anterior |
| 11 | `client.copy_model_version(src_uri, dst_name)` | Promover entre entornos (estrategia "deploy models") |
| 12 | `mlflow.pyfunc.load_model("models:/name@champion")` | Inferencia sin mencionar versiones |
| 13 | `client.set_registered_model_alias(name, "champion", previous)` | **Rollback** |
| 14 | `mlflow.openai.autolog()` / `@mlflow.trace(span_type=...)` | Tracing de GenAI |
| 15 | `mlflow.genai.register_prompt / load_prompt / set_prompt_alias` | Versionar y promover prompts |
| 16 | `mlflow.genai.evaluate(data, predict_fn, scorers)` | Quality gate de GenAI |

## Qué decir de las decisiones de diseño (en inglés, en la entrevista)

- *"Environments are schemas here because Free Edition has one catalog; in a company they'd be separate catalogs or workspaces with different permissions. The code is the same."*
- *"I used deploy models to keep it simple and to guarantee prod runs the exact artifact we validated. Databricks' default is deploy code: the same training notebook runs as a job per environment through Asset Bundles and CI/CD. My train notebook already takes the environment as a parameter, so both work."*
- *"The approval tag plays the role of the MLflow 3 deployment job's approval step."*
- *"The PSI check is what Lakehouse Monitoring does for you on a schedule, with alerts on top."*

## Con Asset Bundle (recomendado)

En vez de ejecutar los notebooks a mano, despliégalos como jobs con `databricks.yml` (targets dev/staging/prod). Los pasos y los comandos uno a uno están en [BUNDLE.md](BUNDLE.md).
