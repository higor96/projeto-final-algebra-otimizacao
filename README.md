# Projeto Final: Álgebra Linear e Otimização para Machine Learning

Código de validação numérica e relatório do projeto final da disciplina do IC/UNICAMP (2º semestre de 2026).

## Como rodar

```bash
# 1. Sincronizar o ambiente com o lockfile determinístico
uv sync

# 2. Executar a validação completa de todas as questões
uv run python src/main.py

# 3. (Opcional) Executar módulos individuais por questão
uv run python src/questao1.py
uv run python src/questao2.py
uv run python src/questao3.py
uv run python src/questao4.py
uv run python src/questao5.py
uv run python src/questao6.py
uv run python src/bonus.py
```

## Estrutura

```
src/
  data.py         dataset D, matrizes A e B, matriz de design e z-score
  plots.py        configuração do matplotlib e função para salvar figuras
  questao1.py     normas, escala (z-score, MinMax, Mahalanobis) e k-NN
  questao2.py     posto, multicolinearidade e mínimos quadrados
  questao3.py     projeção, teorema espectral, SVD, pseudoinversa e decomposição polar
  questao4.py     gradiente, Jacobiano, Hessiana, vale plano, Ridge e diferenças finitas
  questao5.py     condicionamento, z-score e regressão logística (gradiente e Newton)
  questao6.py     SGD com mini-batch, Polyak, Nesterov, Adam e Newton
  bonus.py        soft-thresholding, ISTA e FISTA
  main.py         roda tudo
relatorio/        relatorio.tex, uma seção por arquivo em secoes/ e as figuras
projeto_guia_algebra_otimizacao.ipynb   notebook que roda os módulos acima
```

## Relatório

O relatório está em `relatorio/relatorio.tex`. O PDF pode ser gerado com o `tectonic`:

```bash
cd relatorio && tectonic relatorio.tex
```
