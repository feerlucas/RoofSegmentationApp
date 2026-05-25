# Roof Segmentation App

Aplicativo em Python para destacar regiões candidatas a telhados em imagens aéreas. O projeto usa OpenCV para processamento de imagem e oferece duas formas de uso: interface desktop em Tkinter e CLI para processamento em lote.

> Este projeto usa segmentação por limiar e contornos. Ele destaca regiões candidatas, mas não substitui um modelo treinado de visão computacional para detecção precisa em cenários reais complexos.

## Funcionalidades

- Segmentação com pré-processamento, morfologia e filtro por área mínima.
- Sobreposição verde preservando a imagem original como referência visual.
- Salvamento automático da imagem segmentada e da máscara binária.
- Interface desktop simples para selecionar imagens.
- CLI para automatizar processamento em lote.
- Testes automatizados e configuração de lint.

## Requisitos

- Python 3.10 ou superior.
- Tkinter instalado no sistema para usar a interface gráfica.

No Linux, se o Tkinter não estiver instalado:

```bash
sudo apt-get install python3-tk
```

## Instalação

Clone o repositório e instale o projeto em modo editável:

```bash
git clone https://github.com/feerlucas/RoofSegmentationApp.git
cd RoofSegmentationApp
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Para instalar também as ferramentas de desenvolvimento:

```bash
python -m pip install -e ".[dev]"
```

## Uso

Interface desktop:

```bash
python roof.py
```

Também é possível abrir pelo módulo instalado:

```bash
python -m roof_segmentation
```

CLI:

```bash
roof-segmentation-cli caminho/para/imagem.png --output-dir saida
```

Exemplo com ajuste de parâmetros:

```bash
roof-segmentation-cli imagem.png --threshold 130 --min-area 500
```

Por padrão, os arquivos são salvos em `~/Desktop/roofs` quando a área de trabalho existe. Caso contrário, são salvos em `~/roofs`.

## Desenvolvimento

Execute os testes:

```bash
pytest
```

Execute o lint:

```bash
ruff check .
```

Estrutura principal:

```text
roof.py                       # entrada compatível com a versão antiga
roof_segmentation/
  cli.py                      # comandos para processamento em lote
  gui.py                      # interface Tkinter
  segmentation.py             # pipeline de processamento de imagem
tests/
  test_segmentation.py        # testes do pipeline
```

## Limitações

A abordagem atual é heurística: usa brilho, contornos e área mínima. Para resultados de produção em imagens aéreas variadas, o próximo passo recomendado é treinar ou integrar um modelo de segmentação supervisionada, como U-Net, DeepLab ou YOLO segmentation, com dataset anotado de telhados.
