# Asset Bundle: los comandos uno a uno

`databricks.yml` describe como código los jobs del PoC. El **mismo fichero** se despliega a tres *targets*: `dev`, `staging` y `prod`. Esto es "deploy code": lo que viaja entre entornos es el código, no se hace nada a mano en la UI.

| Job | Target | Qué ejecuta |
|---|---|---|
| `setup_job` | dev | `00_setup` (una sola vez: crea los 3 schemas y sus datos) |
| `train_job` | dev, staging, prod | `01_train` → `02_validate_and_promote` en el entorno del target |
| `promote_job` | staging | `03` dev → staging, y gate en staging |
| `promote_job` | prod | `03` staging → prod (exige `approved_by`), y gate en prod |
| `inference_job` | prod | `04_batch_inference`, programado a diario (pausado por defecto) |

## 0 · Instalar el CLI (una vez, en tu portátil)

```bash
# macOS
brew tap databricks/tap && brew install databricks
# Windows
winget install Databricks.DatabricksCLI
# Linux / WSL
curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh

databricks --version
```

## 1 · `databricks auth login`: conectar con tu workspace

```bash
databricks auth login --host https://<tu-workspace>.cloud.databricks.com
```
Abre el navegador, inicias sesión y se guarda un perfil (OAuth, sin tokens en el código). Pulsa Enter para llamarlo `DEFAULT`.

## 2 · `databricks bundle validate`: comprobar sin desplegar

```bash
cd poc
databricks bundle validate -t dev
```
Resuelve variables, comprueba el YAML y te enseña dónde se desplegará. **En la entrevista:** es lo primero que corre el CI en cada pull request.

## 3 · `databricks bundle deploy`: subir código y crear los jobs

```bash
databricks bundle deploy -t dev
```
Sube los notebooks a `/Workspace/Users/<tú>/.bundle/transformer-failure-mlops/dev` y crea los jobs. En `mode: development` aparecen con el prefijo `[dev tu_nombre]`. Míralos en **Jobs & Pipelines**.

## 4 · `databricks bundle run`: ejecutar un job

```bash
databricks bundle run setup_job -t dev            # una sola vez
databricks bundle run train_job -t dev            # entrena + quality gate en dev
databricks bundle run train_job -t dev --params n_estimators=5   # un challenger más débil: el gate lo rechaza
```
`--params` rellena los parámetros del job, que llegan a los widgets del notebook.

## 5 · Promover a staging

```bash
databricks bundle deploy -t staging
databricks bundle run promote_job -t staging      # copia dev@champion → staging y lo valida
```

## 6 · Promover a prod (con aprobación humana)

```bash
databricks bundle deploy -t prod
databricks bundle run promote_job -t prod                          # FALLA a propósito: falta approved_by
databricks bundle run promote_job -t prod --params approved_by=Jhonny
databricks bundle run inference_job -t prod                        # puntúa con prod@champion
```

## 7 · Otros comandos útiles

```bash
databricks bundle summary -t prod      # qué recursos hay desplegados y sus URLs
databricks bundle destroy -t dev       # borra lo desplegado en dev (no borra tablas ni modelos)
```

## Lo que falta para que sea "de empresa" (para contarlo)

- **CI/CD:** un workflow de GitHub Actions que en cada PR ejecute `bundle validate` y tests, al hacer merge a `master` haga `bundle deploy -t staging` y `bundle run promote_job -t staging`, y en una *release* haga `bundle deploy -t prod`. Se autentica con un **service principal** (`DATABRICKS_CLIENT_ID` / `DATABRICKS_CLIENT_SECRET` como secretos del repo), nunca con tu usuario.
- **Un workspace o catálogo por entorno:** cada target con su propio `workspace.host`.
- **`run_as` service principal en prod**, para que los jobs no dependan de una persona.
- **Branch protection** en `master`: aprobación de otra persona + CI en verde antes del merge.
- **Plantilla oficial:** `databricks bundle init mlops-stacks` genera todo esto.

**Say it in English:** *"The whole project is a Databricks Asset Bundle: jobs are defined as code with one target per environment. CI runs `bundle validate` on every pull request, a merge to main deploys to staging and runs the promotion job, and a release deploys to prod under a service principal. Promotion to prod needs an explicit approval."*
