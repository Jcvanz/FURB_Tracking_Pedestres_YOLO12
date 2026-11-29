# 🚶‍♂️ Análise Espaço-Temporal de Fluxo de Pedestres em Praças Públicas

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20FP16-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YOLO12](https://img.shields.io/badge/Detector-YOLO12%20Fine--Tuned-00FFFF?style=for-the-badge)
![BoT-SORT](https://img.shields.io/badge/Tracker-BoT--SORT%20%2B%20ReID-8A2BE2?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/Clusters-scikit--learn%20DBSCAN-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

> **Universidade Regional de Blumenau (FURB)**  
> **Disciplina:** Processamento de Imagens — **Prof. Aurélio Hoppe**  
> **Referência Científica:** *Street Seating for Vital Places: Quantifying the impact of street seating on place vitality utilizing trajectory-based vitality metrics* (N. Wolff, TU Delft, 2024)

Sistema completo de **Visão Computacional e Processamento de Imagens** para detecção, rastreamento contínuo (*Multi-Object Tracking*) e extração de métricas de vitalidade urbana (fluxo, rotas predominantes e zonas de permanência) em vídeos de monitoramento de praças públicas.

---

## ✨ Principais Funcionalidades

- 🎯 **Detector YOLO12 Ajustado ao Cenário (`yolo12_pessoas.pt`):** modelo *fine-tuned* com **560 imagens reais das praças** (**88,3% de Precisão** e **87,8% de mAP@50**), combinado com **Zoom Inteligente de Horizonte** (`horizon_zoom`) para detectar pedestres distantes na metade superior da cena sem duplicar caixas em primeiro plano.
- 🧠 **Rastreador `GatedReIDBoTSORT` (BoT-SORT Customizado):**
  - **ReID Condicionado (`conf ≥ 90%` e sem oclusão):** extrai descritores de aparência apenas quando a pessoa está nítida e isolada, evitando contaminar o *embedding* durante cruzamentos.
  - **Guarda Anti-Troca por Cor de Roupa (HSV):** histogramas separados de tronco e pernas congelados antes de oclusões para impedir trocas de ID quando duas pessoas se cruzam.
  - **Associação Adaptativa de Passos Curtos:** evita quebra de ID em pedestres pequenos ao fundo.
- 🛡️ **Filtragem Inteligente Contra Falsos Positivos Fixos:**
  - **Subtração Automática de Fundo Mediano:** reconstrói em ~0,2s a imagem da praça vazia ao longo do vídeo e descarta automaticamente estruturas imóveis do cenário (postes, tabelas de basquete, lixeiras, aparelhos de ginástica).
  - **Validação Dupla por Perspectiva:** sensibilidade adaptativa para quem caminha (proporcional à altura aparente da caixa) e rigor elevado para objetos estáticos.
- 🗺️ **Mapa Unificado de Fluxo e Rotas Principais (`mapa_fluxo.png`):** combina o **mapa de calor de fluxo** (`pessoas em movimento/min`, paleta `turbo`) com **agrupamento de trajetórias completas em flechas contínuas de ponta a ponta** (1 rota limpa por corredor utilizado, colorida conforme o volume de passagem).
- 📍 **Zonas de Permanência com `scikit-learn` (`DBSCAN`):** identificação automática de aglomerações de parada/convivência (bancos, quadras, parquinhos) via suavização **Savitzky-Golay** + clusterização espacial.
- ⚡ **Alta Performance em GPU (`FP16` + *Prefetch* Paralelo):** uso nativo de *Tensor Cores* (`FP16`) aliado à decodificação de frames em *thread* paralela (`grab/retrieve`), processando vídeos Full HD de 31 minutos ~3× mais rápido que o tempo real.
- 🌐 **Aplicação Web Própria de Treinamento Ativo (`treinador_web.py`):** interface local no navegador com caça multi-escala/filtros (*CLAHE*, *Gamma + Unsharp Mask*, blocos `2×2` e `3×3`), busca por meta de `N` pessoas, zoom no scroll até `1400%` e botão integrado de retreinamento na GPU.

---

## 🏗️ Arquitetura do Pipeline

```mermaid
flowchart LR
    A["Vídeos Full HD (1920x1080)\nvideos/video_01..06.mp4"] --> B["Prefetch Paralelo CPU\n+ Fundo Mediano (13 amostras)"]
    B --> C["YOLO12 Fine-Tuned (FP16)\n960px Geral + 832px Zoom Horizonte"]
    C --> D["GatedReIDBoTSORT\nKalman + ReID (>=90%) + Cor HSV"]
    D --> E["Validação por Perspectiva\nMovimento vs. Cenário Fixo"]
    E --> F["Savitzky-Golay + DBSCAN\nVelocidade, Distância e Permanência"]
    F --> G["Saídas em resultados/final/\nmapa_fluxo.png + video_tracking.mp4 + CSV/JSON"]
```

---

## 📂 Estrutura do Projeto

```text
processamento_imagem/
├── analise_fluxo.ipynb            # Notebook principal: detecção, tracking, mapas, vídeos e métricas
├── treinamento_yolo12.ipynb       # Notebook de preparação de dataset (CVAT/Label Studio) e treino YOLO12
├── treinador_web.py               # Servidor local de Active Learning + anotação assistida + treino GPU
├── iniciar_treinador_web.bat      # Atalho Windows para abrir a ferramenta Web em 1 clique
├── web_treinador/
│   └── index.html                 # Interface gráfica interativa (zoom 1400%, filtros, caça automática)
├── modelos/
│   └── yolo12_pessoas.pt          # Pesos YOLO12 treinados especificamente nas praças (560 imagens)
├── videos/
│   └── video_01.mp4 .. video_06.mp4
├── dataset/                       # Frames brutos, anotações CVAT/Web e split treino/validação sem vazamento
└── resultados/
    └── final/                     # Resultados consolidados por vídeo (mapas, vídeos anotados, CSVs e JSONs)
        ├── video_01/
        ├── video_02/
        ├── video_03/
        ├── video_04/
        ├── video_05/
        └── video_06/
```

---

## 📊 Resultados Gerados por Vídeo (`resultados/final/`)

Para cada vídeo processado, o pipeline gera automaticamente dentro de `resultados/final/<video>/`:

| Arquivo | Descrição |
| :--- | :--- |
| **`mapa_fluxo.png`** | **Imagem principal unificada:** mapa de calor de fluxo (`pessoas em movimento/min`) + **1 flecha contínua de ponta a ponta por caminho utilizado**, colorida de azul (menor fluxo) a vermelho (maior fluxo). |
| **`video_tracking.mp4`** | Vídeo contínuo anotado com caixas sólidas suavizadas (sem piscar), rastro de deslocamento, `ID + % de confiança` e painel em tempo real. |
| **`trajetorias.csv`** | Série temporal ponto a ponto (`frame_idx`, `timestamp_s`, `track_id`, `bbox`, `smooth_foot_x/y`, `confidence`, cores de roupa, velocidade em `px/s`, distância acumulada e estado `em_movimento`/`parado`). |
| **`resumo_por_id.csv`** | Consolidação por indivíduo rastreado: duração, deslocamento total, confiança efetiva, diferença contra o fundo vazio (`fg_pct`) e classificação final. |
| **`objetos_estaticos.csv`** | Coordenadas de elementos fixos do cenário filtrados automaticamente (`objeto_cenario_fixo` / `objeto_estatico`), úteis para auditoria e exemplos negativos. |
| **`estatisticas.json`** | Relatório executivo do vídeo: contagem estimada de trajetórias válidas, tempo médio de acompanhamento, distância acumulada, zonas de permanência `DBSCAN` e diagnóstico do uso do ReID. |

### Resumo Quantitativo dos 6 Vídeos Analisados (~3h06 de vídeo Full HD)

| Vídeo | Resolução / Duração | Trajetórias Válidas | Tempo Médio de Acompanhamento | Velocidade Média (`px/s`) | Tempo Acumulado de Permanência |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`video_01`** | `1920×1080` · 31,0 min | **969** | **27,19 s** | 29,95 px/s | 15.513,4 s |
| **`video_02`** | `1920×1080` · 31,0 min | **332** | **48,30 s** | 32,87 px/s | 10.519,3 s |
| **`video_03`** | `1920×1080` · 31,0 min | **739** | **30,79 s** | 34,79 px/s | 11.408,7 s |
| **`video_04`** | `1920×1080` · 31,0 min | **836** | **27,09 s** | 41,64 px/s | 12.571,5 s |
| **`video_05`** | `1920×1080` · 31,0 min | **491** | **20,66 s** | 37,32 px/s | 5.808,3 s |
| **`video_06`** | `1920×1080` · 31,0 min | **1.200** | **27,75 s** | 34,40 px/s | 15.397,1 s |

---

### 🖼️ Vitrine Visual — Mapas de Fluxo e Rotas Principais (`resultados/final/`)

#### Vídeo 01 — Praça / Academia ao Ar Livre, Rampa e Quadra
<img width="2077" height="1159" alt="mapa_fluxo" src="https://github.com/user-attachments/assets/89cc20d3-7358-4bd9-aa48-6fa5fa9d9755" />
- 📂 Artefatos: [`mapa_fluxo.png`](resultados/final/video_01/mapa_fluxo.png) · [`video_tracking.mp4`](resultados/final/video_01/video_tracking.mp4) · [`estatisticas.json`](resultados/final/video_01/estatisticas.json) · [`trajetorias.csv`](resultados/final/video_01/trajetorias.csv) · [`resumo_por_id.csv`](resultados/final/video_01/resumo_por_id.csv)

---

#### Vídeo 02 — Parquinho Infantil, Balanços, Mesas e Quadra
<img width="2077" height="1159" alt="mapa_fluxo" src="https://github.com/user-attachments/assets/33acb3bc-f499-44fa-bd6b-e93b155b1213" />
- 📂 Artefatos: [`mapa_fluxo.png`](resultados/final/video_02/mapa_fluxo.png) · [`video_tracking.mp4`](resultados/final/video_02/video_tracking.mp4) · [`estatisticas.json`](resultados/final/video_02/estatisticas.json) · [`trajetorias.csv`](resultados/final/video_02/trajetorias.csv) · [`resumo_por_id.csv`](resultados/final/video_02/resumo_por_id.csv)

---

#### Vídeo 03 — Quadra Poliesportiva e Passeio Lateral
<img width="2077" height="1159" alt="mapa_fluxo" src="https://github.com/user-attachments/assets/6c87cdb6-6acc-4d45-b39b-2d5a1a5ea25c" />
- 📂 Artefatos: [`mapa_fluxo.png`](resultados/final/video_03/mapa_fluxo.png) · [`video_tracking.mp4`](resultados/final/video_03/video_tracking.mp4) · [`estatisticas.json`](resultados/final/video_03/estatisticas.json) · [`trajetorias.csv`](resultados/final/video_03/trajetorias.csv) · [`resumo_por_id.csv`](resultados/final/video_03/resumo_por_id.csv)

---

#### Vídeo 04 — Bancos Centrais, Bicicletário, Academia e Corredor Principal
<img width="2077" height="1159" alt="mapa_fluxo" src="https://github.com/user-attachments/assets/7101f89c-fc15-4168-9b68-8e49739d80e7" />
- 📂 Artefatos: [`mapa_fluxo.png`](resultados/final/video_04/mapa_fluxo.png) · [`video_tracking.mp4`](resultados/final/video_04/video_tracking.mp4) · [`estatisticas.json`](resultados/final/video_04/estatisticas.json) · [`trajetorias.csv`](resultados/final/video_04/trajetorias.csv) · [`resumo_por_id.csv`](resultados/final/video_04/resumo_por_id.csv)

---

#### Vídeo 05 — Arquibancada de Madeira, Pátio Colorido e Calçada Superior
<img width="2077" height="1159" alt="mapa_fluxo" src="https://github.com/user-attachments/assets/5ed8aa4c-a014-4172-8d34-c4199b8d0cb3" />
- 📂 Artefatos: [`mapa_fluxo.png`](resultados/final/video_05/mapa_fluxo.png) · [`video_tracking.mp4`](resultados/final/video_05/video_tracking.mp4) · [`estatisticas.json`](resultados/final/video_05/estatisticas.json) · [`trajetorias.csv`](resultados/final/video_05/trajetorias.csv) · [`resumo_por_id.csv`](resultados/final/video_05/resumo_por_id.csv)

---

#### Vídeo 06 — Vista Noturna/Entardecer da Quadra e Aparelhos de Ginástica
<img width="2077" height="1159" alt="mapa_fluxo" src="https://github.com/user-attachments/assets/bedbc897-0c7f-4735-b60b-03c38986db63" />
- 📂 Artefatos: [`mapa_fluxo.png`](resultados/final/video_06/mapa_fluxo.png) · [`video_tracking.mp4`](resultados/final/video_06/video_tracking.mp4) · [`estatisticas.json`](resultados/final/video_06/estatisticas.json) · [`trajetorias.csv`](resultados/final/video_06/trajetorias.csv) · [`resumo_por_id.csv`](resultados/final/video_06/resumo_por_id.csv)

---

## 🚀 Como Executar

### 1. Pré-requisitos
- **Python 3.10+** (recomendado GPU NVIDIA com suporte a CUDA para aceleração `FP16`).
- O próprio notebook instala automaticamente qualquer dependência ausente (`ultralytics`, `supervision`, `opencv-python`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`, `pyyaml`, `torchvision`).

### 2. Rodando a Análise Principal (`analise_fluxo.ipynb`)
1. Coloque os vídeos `.mp4` na pasta `videos/`.
2. Abra `analise_fluxo.ipynb` e ajuste na **Célula 3 (`CONFIG`)** conforme desejado:
   - **Teste rápido de 30s:** `"test_mode": True`
   - **Execução completa de todos os vídeos (com vídeo demo de 2 min):** `"test_mode": False` e `"video_render_mode": "demo"`
   - **Execução completa gravando os 31 min inteiros de MP4:** `"test_mode": False` e `"video_render_mode": "full"`
   - *(Opcional)* Para salvar diretamente em `resultados/final`: `"output_dir": Path("resultados/final")`
3. Execute **Run All**. O peso customizado `modelos/yolo12_pessoas.pt` será carregado automaticamente.

### 3. Usando o Treinador Web Interativo (`treinador_web.py`)
Para anotar novos frames com auxílio de IA multi-filtros e retreinar o modelo localmente:
```powershell
# Pelo atalho no Windows:
.\iniciar_treinador_web.bat

# Ou via terminal:
python treinador_web.py
```
Acesse `http://127.0.0.1:8765` no navegador:
- Jogue novas imagens na fila, use o modo **Caça-Pessoas** (varredura em múltiplas escalas + *CLAHE* + realce *Gamma/Unsharp*) ou informe o número `N` de pessoas na cena;
- Use o **scroll do mouse** para dar zoom de até `1400%` nos pedestres ao fundo, aprove/ajuste as caixas e clique em **Treinar Modelo** para atualizar `modelos/yolo12_pessoas.pt` automaticamente.

---

## 📈 Métricas do Modelo Treinado (`modelos/yolo12_pessoas.pt`)

| Conjunto de Dados | Imagens Anotadas | Precisão (`P`) | Revocação (`R`) | `mAP@50` | `mAP@50-95` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Praças Públicas (CVAT + Web Active Learning) | **560 imagens** (split em blocos temporais de 60s) | **88,3%** | **82,8%** | **87,8%** | **48,5%** |
