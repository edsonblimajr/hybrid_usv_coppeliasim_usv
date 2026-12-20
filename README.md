# Hybrid USV path planning — CoppeliaSim

Implementação em Python do método híbrido descrito em Xu et al., *Ocean Engineering* 298 (2024), 117210:
- Bidirectional A* com vizinhança de oito direções e heurística Euclidiana.
- Pontos de extração nas inflexões e ao longo dos segmentos.
- DWA com limites cinemáticos/dinâmicos, distância de frenagem, previsão de 2 s,
  domínio de segurança, avaliação COLREGs (head-on/crossing) e distância à rota global.
- Controle cinemático por atualização direta de pose do objeto `/usv`. Não usa motores,
  juntas, atuadores ou `sim.setObjectVelocity()`.

## 1. Requisitos

- CoppeliaSim aberto com a cena `cena_sim_artigo_usv.ttt`.
- ZeroMQ Remote API habilitada no CoppeliaSim (normalmente o servidor remoto padrão).
- Python 3.9+.

```bash
python -m pip install -r requirements.txt
```

## 2. Executar


```bash
python hybrid_usv_coppeliasim.py --dynamic "/Cuboid[3]" --dynamic "/Cuboid[4]"
```

## 3. Arquivos de saída

- `bidirectional_astar_result.png`: mapa de ocupação, nós explorados pela busca para
  frente (azul), busca para trás (amarelo), caminho global (vermelho), início e destino.
- `hybrid_usv_execution.png`: rota global e trajetória executada pelo DWA.
- `usv_trace.csv`: x, y, yaw, velocidade longitudinal e taxa de guinada por passo.

## 4. Parâmetros do artigo e adaptação à cena

Parâmetros publicados na Tabela 3: velocidade longitudinal máxima 1.5 m/s,
taxa de guinada máxima ±0.3491 rad/s, aceleração longitudinal 0.2 m/s²,
aceleração de guinada 0.8727 rad/s², resolução de velocidade 0.02 m/s,
resolução de guinada 0.0175 rad/s e rumo inicial 120°.
Tabela 5: α=0.05, β=0.2, γ=0.3, η=0.15, λ=0.2; horizonte de previsão 2 s.

Para manter a execução interativa e estável em uma cena de escala desconhecida, esta
implementação usa inicialmente amostragens um pouco mais grossas (0.10 m/s e
0.0873 rad/s) e velocidade máxima 1.0 m/s. Esses parâmetros podem ser alterados
na classe `Config`. O domínio de segurança do artigo é R=6L; como o modelo da cena
pode ter outra escala, o script usa inicialmente um raio USV configurável.

## 5. Observações importantes

1. O script usa o bounding box das formas da cena para rasterizar os obstáculos. A
   rasterização é conservadora e infla cada obstáculo por `--inflation`.
2. O chão define a área de busca. O objetivo deve estar dentro dele e em uma região livre.
3. A cena enviada não tem `/Goal`; portanto informe o destino por `--goal X Y`.
4. Para embarcações móveis, informe cada alias com `--dynamic /alias`. A velocidade é
   estimada pela diferença entre amostras de posição.
5. O movimento do USV é uma integração cinemática planar (v=0), aplicada diretamente
   com `setObjectPosition` e `setObjectOrientation`. Não é um modelo hidrodinâmico nem
   simulação de forças/propulsão.
6. O gráfico A* é salvo antes da execução local, permitindo avaliar a busca global mesmo
   se a simulação DWA precisar de ajuste.

## 6. Convenção de coordenadas

O código assume X,Y do mundo do CoppeliaSim e yaw em torno de Z. O heading é medido
a partir do eixo +X, anti-horário. Se o modelo `/usv` tiver o eixo longitudinal apontando
para -X ou +Y no referencial local, ajuste `HEADING_OFFSET` na função `set_pose` antes
de executar; o script deixa essa convenção explícita para facilitar a calibração.

## Referência

Xu, D. et al. (2024). *Hybrid path planning method for USV using bidirectional A* and
improved DWA considering the manoeuvrability and COLREGs*. Ocean Engineering, 298,
117210. https://doi.org/10.1016/j.oceaneng.2024.117210

