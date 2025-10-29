import random
import matplotlib.pyplot as plt
import numpy as np

nomes = ["New York", "Los Angeles", "Chicago", "Minneapolis", "Denver", "Dallas",
         "Seattle", "Boston", "San Francisco", "St. Louis", "Houston", "Phoenix", "Salt Lake City"]

print("Cidades a serem visitadas:")
print(", ".join([f"{i} = {cidade}" for i, cidade in enumerate(nomes)]))

USA13 = [
    [0, 2451, 713, 1018, 1631, 1374, 2408, 213, 2571, 875, 1420, 2145, 1972],
    [2451, 0, 1745, 1524, 831, 1240, 959, 2596, 403, 1589, 1374, 357, 579],
    [713, 1745, 0, 355, 920, 803, 1737, 851, 1858, 262, 940, 1453, 1260],
    [1018, 1524, 355, 0, 700, 862, 1395, 1123, 1584, 466, 1056, 1280, 987],
    [1631, 831, 920, 700, 0, 663, 1021, 1769, 949, 796, 879, 586, 371],
    [1374, 1240, 803, 862, 663, 0, 1681, 1551, 1765, 547, 225, 887, 999],
    [2408, 959, 1737, 1395, 1021, 1681, 0, 2493, 678, 1724, 1891, 1114, 701],
    [213, 2596, 851, 1123, 1769, 1551, 2493, 0, 2699, 1038, 1605, 2300, 2099],
    [2571, 403, 1858, 1584, 949, 1765, 678, 2699, 0, 1744, 1645, 653, 600],
    [875, 1589, 262, 466, 796, 547, 1724, 1038, 1744, 0, 679, 1272, 1162],
    [1420, 1374, 940, 1056, 879, 225, 1891, 1605, 1645, 679, 0, 1017, 1200],
    [2145, 357, 1453, 1280, 586, 887, 1114, 2300, 653, 1272, 1017, 0, 504],
    [1972, 579, 1260, 987, 371, 999, 701, 2099, 600, 1162, 1200, 504, 0],
]


def imprimir_matriz(matriz, nomes):
    print("\nMatriz de distâncias:")
    print("     ", end="")
    for i in range(len(nomes)):
        print(f"{i:5}", end="")
    print()
    for i in range(len(matriz)):
        print(f"{i:2} |", end="")
        for j in range(len(matriz[i])):
            print(f"{matriz[i][j]:5}", end="")
        print()

def distancia_total(rota, matriz):
    distancia_total = 0
    for i in range(len(rota) - 1):
        distancia_total += matriz[rota[i]][rota[i + 1]]
    distancia_total += matriz[rota[-1]][rota[0]]
    return distancia_total

def rota_valida(rota, n_cidades):
    return sorted(rota) == list(range(n_cidades))

def rota_com_distancia(rota, nomes_cidades, matriz_distancias):
    print("\nPercurso com distâncias:")
    for i in range(len(rota)):
        cidade_atual = rota[i]
        proxima_cidade = rota[i + 1] if i < len(rota) - 1 else rota[0]
        distancia = matriz_distancias[cidade_atual][proxima_cidade]
        print(f"{nomes_cidades[cidade_atual]} -> {nomes_cidades[proxima_cidade]}: {distancia} km")

def mostrar_rota(rota, nomes_cidades):
    percurso = " -> ".join([nomes_cidades[i] for i in rota])
    percurso += f" -> {nomes_cidades[rota[0]]}"
    return percurso

def criar_populacao_inicial(tamanho_populacao, n_cidades):
    populacao = []
    for _ in range(tamanho_populacao):
        individuo = list(range(n_cidades))
        random.shuffle(individuo)
        populacao.append(individuo)
    return populacao


def calcular_fitness_populacao(populacao, matriz_distancias):
    fitness = []
    for individuo in populacao:
        distancia = distancia_total(individuo, matriz_distancias)
        fitness.append(distancia)
    return fitness


def selecao_torneio(populacao, fitness, tamanho_torneio=3):
    indices = random.sample(range(len(populacao)), tamanho_torneio)
    melhor_idx = indices[0]
    for idx in indices:
        if fitness[idx] < fitness[melhor_idx]:
            melhor_idx = idx
    return populacao[melhor_idx]


def crossover_ox(pai1, pai2, taxa_crossover=0.9):
    if random.random() > taxa_crossover:
        return pai1.copy(), pai2.copy()
    n = len(pai1)
    ponto1, ponto2 = sorted(random.sample(range(n), 2))

    def criar_filho(pai_a, pai_b):
        filho = [None] * n

        for i in range(ponto1, ponto2 + 1):
            filho[i] = pai_a[i]

        pos = (ponto2 + 1) % n
        for gene in pai_b:
            if gene not in filho:
                filho[pos] = gene
                pos = (pos + 1) % n
                if pos == ponto1:
                    pos = (ponto2 + 1) % n

        return filho

    filho1 = criar_filho(pai1, pai2)
    filho2 = criar_filho(pai2, pai1)

    return filho1, filho2

def mutacao_swap(individuo, taxa_mutacao=0.05):
    if random.random() <= taxa_mutacao:
        i, j = random.sample(range(len(individuo)), 2)
        individuo[i], individuo[j] = individuo[j], individuo[i]
    return individuo


def aplicar_elitismo(populacao, fitness, n_elites=5):
    indices_ordenados = sorted(range(len(fitness)), key=lambda i: fitness[i])
    elites = [populacao[i] for i in indices_ordenados[:n_elites]]
    return elites


def algoritmo_genetico(matriz_distancias, execucao_num=1):

    n_cidades = len(matriz_distancias)
    tamanho_populacao = 50
    geracoes = 400
    taxa_crossover = 0.9
    taxa_mutacao = 0.05
    elitismo = 5

    #população inicial
    populacao = criar_populacao_inicial(tamanho_populacao, n_cidades)
    fitness = calcular_fitness_populacao(populacao, matriz_distancias)

    melhores_fitness = []

    for geracao in range(geracoes):
        #elitismo
        nova_populacao = aplicar_elitismo(populacao, fitness, elitismo)


        while len(nova_populacao) < tamanho_populacao:
            pai1 = selecao_torneio(populacao, fitness, 3)
            pai2 = selecao_torneio(populacao, fitness, 3)

            # Crossover
            filho1, filho2 = crossover_ox(pai1, pai2, taxa_crossover)

            # Mutação
            filho1 = mutacao_swap(filho1, taxa_mutacao)
            filho2 = mutacao_swap(filho2, taxa_mutacao)

            nova_populacao.extend([filho1, filho2])

        populacao = nova_populacao[:tamanho_populacao]
        fitness = calcular_fitness_populacao(populacao, matriz_distancias)

        melhor_fitness = min(fitness)
        melhores_fitness.append(melhor_fitness)

        if geracao % 50 == 0:
            print(f"Execução {execucao_num}: Geração {geracao}, Melhor: {melhor_fitness}")

    #melhor indivíduo final
    melhor_idx = fitness.index(min(fitness))
    melhor_individuo = populacao[melhor_idx]
    melhor_fitness_final = fitness[melhor_idx]

    return melhor_individuo, melhor_fitness_final, melhores_fitness


def experimentos():
    print("teste")

    resultados_finais = []
    historicos_convergencia = []
    melhores_rotas = []

    for execucao in range(30):
        print(f"\nExecução {execucao + 1}/30:")
        melhor_rota, fitness, historico = algoritmo_genetico(USA13, execucao + 1)
        resultados_finais.append(fitness)
        historicos_convergencia.append(historico)
        melhores_rotas.append(melhor_rota)
        print(f"Melhor fitness: {fitness}")

    return resultados_finais, historicos_convergencia, melhores_rotas


def analisar_resultados(resultados_finais, historicos_convergencia, melhores_rotas):

    media = np.mean(resultados_finais)
    desvio_padrao = np.std(resultados_finais)
    melhor_resultado = min(resultados_finais)
    pior_resultado = max(resultados_finais)


    print(f"Média das soluções finais: {media:.2f} km")
    print(f"Desvio padrão: {desvio_padrao:.2f} km")
    print(f"Melhor solução: {melhor_resultado} km")
    print(f"Pior solução: {pior_resultado} km")

    idx_melhor = resultados_finais.index(melhor_resultado)
    melhor_rota_geral = melhores_rotas[idx_melhor]

    print(f"\nMelhor rota encontrada ")
    print(mostrar_rota(melhor_rota_geral, nomes))
    print(f"Distância: {melhor_resultado} km")

    # 2. Gráfico de Convergência
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    convergencia_media = np.mean(historicos_convergencia, axis=0)
    plt.plot(convergencia_media, linewidth=2)
    plt.title('Convergência do Algoritmo Genético')
    plt.xlabel('Geração')
    plt.ylabel('Melhor Fitness (km)')
    plt.grid(True, alpha=0.3)

    # Boxplot dos resultados finais
    plt.subplot(1, 2, 2)
    plt.boxplot(resultados_finais)
    plt.title('Distribuição dos Resultados Finais')
    plt.ylabel('Distância (km)')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


    print("Melhor rota encontrada")

    rota_com_distancia(melhor_rota_geral, nomes, USA13)
    print(f"\nDISTÂNCIA TOTAL: {melhor_resultado} km")


imprimir_matriz(USA13, nomes)
cidades = list(range(1, len(USA13)))
random.shuffle(cidades)
rota_aleatoria = [0] + cidades

print("\nRota teste:", rota_aleatoria + [rota_aleatoria[0]])

if rota_valida(rota_aleatoria, len(USA13)):
    distancia = distancia_total(rota_aleatoria, USA13)
    print("\nRota válida")
    print("Distância total:", distancia, "km")
    print("Percurso:", mostrar_rota(rota_aleatoria, nomes))
else:
    print("Rota inválida")

resultados, convergencias, rotas = experimentos()
analisar_resultados(resultados, convergencias, rotas)