<p align="center">
  <img src="assets/logo_ufcirj.png" alt="Logo UFCI/RJ" height="78" />
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logo_ppges.jpg" alt="Logo PPGES - Programa de Pós-Graduação em Energia e Sociedade" height="78" />
</p>

<h1 align="center">RoboVisionDrone</h1>

<p align="center">
  <strong>Detecção Aérea de Resíduos Sólidos e Simulação de Coleta Autônoma com Visão Computacional</strong><br/>
  <sub>Projeto Acadêmico de Mestrado · PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Mestrado-PPGES%20%7C%20UFCI%2FRJ-0B3C6D?style=flat-square" alt="PPGES UFCI/RJ" />
  <img src="https://img.shields.io/badge/Modelo-YOLO26n-00A884?style=flat-square" alt="YOLO26n" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Dataset-UAVVaste-4A6572?style=flat-square" alt="UAVVaste" />
</p>

---

## Identificação Acadêmica

| Campo | Detalhes |
| :--- | :--- |
| **Instituição** | UFCI/RJ |
| **Programa** | PPGES – Programa de Pós-Graduação em Energia e Sociedade *(Mestrado)* |
| **Disciplina** | Visão Computacional Aplicada à Robótica |
| **Docente** | Prof.ª Dra. Milena Faria Pinto |
| **Discentes** | André R. Drummond · Lincon A. Cangussu · Rodrigo S. da Silva |

---

## Visão Geral

O **RoboVisionDrone** é um pipeline experimental e reprodutível (`seed = 42`) desenvolvido no âmbito do mestrado no **PPGES (UFCI/RJ)** para investigar a **detecção automática de resíduos sólidos em imagens aéreas de VANTs (drones)** e o **planejamento básico de trajetória de coleta robótica**.

O estudo adota a arquitetura **YOLO26n** sobre o benchmark público **UAVVaste** e estrutura o fluxo científico em etapas independentes:

1. Padronização do dataset (COCO → YOLO, classe única `residuo`) e particionamento determinístico (`70% / 15% / 15%`).
2. Inspeção visual das anotações de treinamento.
3. Estudo comparativo entre três regimes de treinamento: ***scratch*** (do zero), ***frozen*** (*backbone* congelado) e ***finetune*** (ajuste completo com transferência de aprendizado).
4. Avaliação quantitativa no conjunto de teste (`Precisão`, `Recall`, `mAP@50` e `mAP@50-95`).
5. Geração de evidências visuais de detecção e simulação de coleta autônoma por heurística do vizinho mais próximo.
6. Auditoria rigorosa de integridade e vazamento de dados entre *splits* (*SHA-256* e *dHash*).

---

## Resultados Experimentais

Avaliação comparativa no conjunto de teste (**117 imagens**, resolução `640px`):

| Estratégia | Épocas | Precisão | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Finetune** *(pesos pré-treinados, rede livre)* | 30 | 0,820 | 0,659 | 0,721 | 0,402 |
| **Finetune** | 100 | **0,893** | 0,700 | **0,756** | 0,426 |
| **Finetune** | 200 | 0,875 | **0,707** | 0,753 | **0,428** |
| **Frozen** *(10 camadas congeladas)* | 30 | 0,847 | 0,637 | 0,711 | 0,372 |
| **Frozen** | 100 | 0,828 | 0,679 | 0,720 | 0,378 |
| **Frozen** | 200 | 0,845 | 0,653 | 0,712 | 0,376 |
| **Scratch** *(treinamento do zero)* | 30 | 0,724 | 0,403 | 0,460 | 0,198 |
| **Scratch** | 100 | 0,788 | 0,524 | 0,602 | 0,313 |
| **Scratch** | 200 | 0,813 | 0,620 | 0,669 | 0,357 |

> Os experimentos evidenciam a vantagem da transferência de aprendizado em cenários de dados aéreos limitados: o modo **Finetune** atinge o melhor equilíbrio entre precisão e cobertura (`mAP@50 = 0,756` e `mAP@50-95 = 0,428`), superando consistentemente o treinamento do zero.

---

## Requisitos e Dependências

- **Python** `3.10+` *(validado em `3.12`)*
- **Git**
- **Espaço em disco:** ~6 GB livres *(dataset original + formato YOLO)*
- **Hardware:** executa em CPU por padrão (`--device cpu`); GPU NVIDIA com CUDA compatível é opcional (`--device 0`)

### Bibliotecas Python

| Biblioteca | Papel no Pipeline |
| :--- | :--- |
| `ultralytics` | Treinamento, validação e inferência YOLO26n *(instala `torch` e `torchvision`)* |
| `opencv-python` | Manipulação de imagens, desenho de caixas delimitadoras e cálculo de *dHash* |
| `pillow` | Leitura de dimensões das imagens na conversão COCO → YOLO |
| `pyyaml` | Geração e leitura de `dataset.yaml` |
| `pandas` | Consolidação e exportação de métricas em CSV |
| `matplotlib` | Plotagem da trajetória simulada de coleta |
| `numpy` | Operações matriciais e composição de comparações visuais na auditoria |

---

## Instalação

### 1. Clonar o repositório

```bash
git clone https://github.com/andrerdrummond/RoboVisionDrone.git
cd RoboVisionDrone
```

### 2. Criar e ativar o ambiente virtual

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar as dependências

```bash
pip install --upgrade pip
pip install ultralytics opencv-python pillow pyyaml pandas matplotlib numpy
```

> **Aceleração por GPU (opcional):** caso disponha de GPU NVIDIA com driver compatível, instale o PyTorch com suporte a CUDA seguindo [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Dataset (UAVVaste)

O diretório `dados/` não é versionado no repositório (`.gitignore`). Faça o download do conjunto **UAVVaste** (~2,80 GB, 772 imagens, 3.718 anotações) no Zenodo:

- **Download:** [UAVVaste dataset | Zenodo (record 8214061)](https://zenodo.org/records/8214061)

Extraia `UAVVasteDataset.zip` dentro de `dados/original/` preservando a estrutura:

```text
dados/
└── original/
    ├── annotations/
    │   └── annotations.json
    └── images/
        └── *.jpg
```

---

## Execução do Pipeline

Execute os scripts a partir da raiz do projeto, na sequência abaixo.

### 1. Preparação do dataset (`COCO → YOLO`)

Unifica as anotações na classe `0: residuo`, particiona as `772` imagens em `train: 540` / `val: 115` / `test: 117` (`seed = 42`) e gera o `dataset.yaml` com o caminho local.

```bash
python 01_preparar_dataset.py
```

**Saídas:** `dados/yolo/` e `dataset.yaml`.

---

### 2. Validação visual das anotações

Gera 10 amostras aleatórias do split de treino com caixas delimitadoras desenhadas para conferência da conversão.

```bash
python 02_visualizar_anotacoes.py
```

**Saída:** `resultados/anotacoes/`.

---

### 3. Treinamento dos modelos

Exige o parâmetro `--modo` (`scratch`, `frozen` ou `finetune`). Configurado com otimizador `AdamW` (`lr0 = 0.001`, `lrf = 0.01`, `weight_decay = 0.0005`, `patience = 50`).

```bash
# Treinamento padrão (30 épocas, 640px, CPU)
python 03_treinar.py --modo finetune

# Experimentos comparativos
python 03_treinar.py --modo frozen --epocas 100
python 03_treinar.py --modo scratch --epocas 200

# Teste rápido de validação do ambiente (1 época)
python 03_treinar.py --modo finetune --epocas 1 --resolucao 640 --batch 4 --device cpu
```

**Parâmetros opcionais:** `--epocas` (padrão `30`), `--resolucao` (padrão `640`), `--batch` (padrão `4`), `--device` (padrão `cpu`).  
**Saída:** `resultados/<modo>_<resolucao>px_<epocas>ep_<timestamp>/weights/best.pt`.

> O repositório já disponibiliza pesos treinados (`30`, `100`, `200` e `500` épocas) em `resultados/`, permitindo executar diretamente avaliação, inferência ou simulação.

---

### 4. Avaliação quantitativa no conjunto de teste

Calcula precisão, recall, `mAP@50`, `mAP@50-95`, curvas PR/F1 e matrizes de confusão no split `test`. Como há múltiplos experimentos salvos por modo em `resultados/`, informe `--pesos`:

```bash
python 04_avaliar.py --modo finetune --pesos resultados/finetune_640px_200ep_20261205_195408/weights/best.pt
```

**Saída:** `resultados/avaliacoes/<modo>_<resolucao>px_<timestamp>/metricas.csv` e gráficos de desempenho.

---

### 5. Geração de detecções visuais

Aplica inferência em lote (`conf = 0.25`) sobre imagens do conjunto de teste e exporta as predições anotadas.

```bash
python 04b_gerar_resultados_visuais.py --modo finetune --pesos resultados/finetune_640px_200ep_20261205_195408/weights/best.pt --quantidade 30
```

**Saída:** `resultados/deteccoes/<modo>_<timestamp>/`.

---

### 6. Simulação de trajetória de coleta

Detecta resíduos em uma imagem (`conf = 0.30`) e calcula a rota de coleta do robô virtual a partir do canto inferior esquerdo via heurística do vizinho mais próximo.

```bash
python 05_simular_coleta.py --pesos resultados/finetune_640px_200ep_20261205_195408/weights/best.pt
```

Para selecionar uma imagem específica:
```bash
python 05_simular_coleta.py --pesos resultados/finetune_640px_200ep_20261205_195408/weights/best.pt --imagem dados/yolo/images/test/img_000006.jpg
```

> Em execução sem interface gráfica, defina `MPLBACKEND=Agg` antes do comando para salvar `simulacao_coleta.png` sem abrir janela interativa.

**Saídas:** `resultados/simulacoes/coleta_<timestamp>/simulacao_coleta.png` e `trajetoria.csv`.

---

### 7. Auditoria de vazamento de dados

Verifica nomes repetidos, duplicatas exatas (*SHA-256*), rótulos ausentes e pares visualmente semelhantes (*dHash* ≤ 5) entre `train`, `val` e `test`. Pode ser executado logo após o passo 1.

```bash
python 07_verificar_vazamento.py
```

**Saídas:** relatórios CSV em `resultados/auditoria/` e comparações lado a lado em `resultados/auditoria/comparacoes_visuais/`.

---

## Estrutura do Repositório

```text
RoboVisionDrone/
├── assets/                         # Identidade visual institucional (UFCI/RJ e PPGES)
├── 01_preparar_dataset.py          # Conversão COCO → YOLO e split train/val/test
├── 02_visualizar_anotacoes.py      # Validação visual das anotações de treino
├── 03_treinar.py                   # Treinamento (scratch, frozen, finetune)
├── 04_avaliar.py                   # Avaliação quantitativa no split de teste
├── 04b_gerar_resultados_visuais.py # Predições visuais em imagens de teste
├── 05_simular_coleta.py            # Simulação de rota de coleta robótica
├── 07_verificar_vazamento.py       # Auditoria de duplicatas e similaridade entre splits
├── caminhos.py                     # Resolução centralizada de diretórios e pesos
├── dataset.yaml                    # Configuração do dataset YOLO
├── yolo26n.pt                      # Pesos base pré-treinados YOLO26n
├── dados/                          # Dataset local (ignorado pelo Git)
└── resultados/                     # Pesos, avaliações, detecções, simulações e auditoria
```

---

## Referência do Dataset

Kraft, M.; Piechocki, M.; Ptak, B.; Walas, K. (2021). *Autonomous, Onboard Vision-Based Trash and Litter Detection in Low Altitude Aerial Images Collected by an Unmanned Aerial Vehicle*. **Remote Sensing**, 13(5), 965. DOI: [`10.3390/rs13050965`](https://doi.org/10.3390/rs13050965).

---

<p align="center">
  <sub><strong>UFCI/RJ</strong> · PPGES – Programa de Pós-Graduação em Energia e Sociedade · Visão Computacional Aplicada à Robótica</sub>
</p>
