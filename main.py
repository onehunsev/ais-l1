import numpy as np
import matplotlib.pyplot as plt
import random
from itertools import combinations
import time
from typing import List, Tuple, Dict


class Product:
    def __init__(self, name: str, calories: float, protein: float, fat: float, carbs: float, price: float):
        self.name = name
        self.calories = calories
        self.protein = protein
        self.fat = fat
        self.carbs = carbs
        self.price = price

    def __repr__(self):
        return f"{self.name}: {self.calories} kcal, {self.protein}g protein, {self.fat}g fat, {self.carbs}g carbs, ${self.price}"


class GeneticAlgorithmDiet:
    def __init__(self, products: List[Product], target_calories: float, target_protein: float,
                 target_fat: float, target_carbs: float, max_price: float, diet_size: int,
                 population_size: int = 100, generations: int = 150, crossover_rate: float = 0.8,
                 mutation_rate: float = 0.1, elitism_count: int = 2):

        self.products = products
        self.num_products = len(products)
        self.target_calories = target_calories
        self.target_protein = target_protein
        self.target_fat = target_fat
        self.target_carbs = target_carbs
        self.max_price = max_price
        self.diet_size = diet_size
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism_count = elitism_count

        # Нормирующие коэффициенты для функции приспособленности
        self.calories_weight = 1.0 / target_calories
        self.protein_weight = 1.0 / target_protein
        self.fat_weight = 1.0 / target_fat
        self.carbs_weight = 1.0 / target_carbs

    def create_individual(self) -> List[int]:
        #Создает случайную особь (хромосому)
        individual = [0] * self.num_products
        indices = random.sample(range(self.num_products), self.diet_size)
        for idx in indices:
            individual[idx] = 1
        return individual

    def calculate_nutrition(self, individual: List[int]) -> Tuple[float, float, float, float, float]:
        #Рассчитывает питательную ценность и стоимость рациона
        calories = 0
        protein = 0
        fat = 0
        carbs = 0
        price = 0

        for i, gene in enumerate(individual):
            if gene == 1:
                calories += self.products[i].calories
                protein += self.products[i].protein
                fat += self.products[i].fat
                carbs += self.products[i].carbs
                price += self.products[i].price

        return calories, protein, fat, carbs, price

    def fitness(self, individual: List[int]) -> float:
        #Функция приспособленности
        calories, protein, fat, carbs, price = self.calculate_nutrition(individual)

        # Штраф за превышение бюджета
        if price > self.max_price:
            return 0.0

        # Штраф за неправильное количество продуктов
        product_count = sum(individual)
        if product_count != self.diet_size:
            return 0.0

        # Расчет отклонений от целевых значений
        calorie_diff = abs(calories - self.target_calories) * self.calories_weight
        protein_diff = abs(protein - self.target_protein) * self.protein_weight
        fat_diff = abs(fat - self.target_fat) * self.fat_weight
        carbs_diff = abs(carbs - self.target_carbs) * self.carbs_weight

        # Общее отклонение (чем меньше, тем лучше)
        total_deviation = calorie_diff + protein_diff + fat_diff + carbs_diff

        # Преобразуем в приспособленность (чем больше, тем лучше)
        fitness_value = 1.0 / (1.0 + total_deviation)
        return fitness_value

    # ОПЕРАТОРЫ СКРЕЩИВАНИЯ
    def single_point_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        #Одноточечное скрещивание
        if random.random() > self.crossover_rate:
            return parent1[:], parent2[:]

        point = random.randint(1, self.num_products - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

        return child1, child2

    def two_point_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        #Двухточечное скрещивание
        if random.random() > self.crossover_rate:
            return parent1[:], parent2[:]

        point1 = random.randint(1, self.num_products - 2)
        point2 = random.randint(point1 + 1, self.num_products - 1)

        child1 = parent1[:point1] + parent2[point1:point2] + parent1[point2:]
        child2 = parent2[:point1] + parent1[point1:point2] + parent2[point2:]

        return child1, child2

    def uniform_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        #Равномерное скрещивание
        child1 = []
        child2 = []

        for i in range(self.num_products):
            if random.random() < 0.5:
                child1.append(parent1[i])
                child2.append(parent2[i])
            else:
                child1.append(parent2[i])
                child2.append(parent1[i])

        return child1, child2

    # ОПЕРАТОРЫ МУТАЦИИ
    def point_mutation(self, individual: List[int]) -> List[int]:
        #Точечная мутация
        mutated = individual[:]
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                mutated[i] = 1 - mutated[i]  # Инвертируем бит
        return mutated

    def inversion_mutation(self, individual: List[int]) -> List[int]:
        #Мутация инверсией
        if random.random() > self.mutation_rate:
            return individual[:]

        mutated = individual[:]
        point1 = random.randint(0, self.num_products - 2)
        point2 = random.randint(point1 + 1, self.num_products - 1)

        # Инвертируем сегмент
        mutated[point1:point2] = reversed(mutated[point1:point2])
        return mutated

    def shift_mutation(self, individual: List[int]) -> List[int]:
        #Мутация сдвигом
        if random.random() > self.mutation_rate:
            return individual[:]

        mutated = individual[:]
        shift = random.randint(1, self.num_products - 1)
        mutated = mutated[shift:] + mutated[:shift]
        return mutated

    def tournament_selection(self, population: List[List[int]], fitnesses: List[float],
                             tournament_size: int = 3) -> List[int]:
        selected = random.sample(list(zip(population, fitnesses)), tournament_size)
        selected.sort(key=lambda x: x[1], reverse=True)
        return selected[0][0][:]

    def run_algorithm(self, crossover_method: str, mutation_method: str) -> Tuple[
        List[int], float, List[float], List[float]]:
        # Инициализация популяции
        population = [self.create_individual() for _ in range(self.population_size)]
        best_fitness_history = []
        avg_fitness_history = []

        crossover_func = {
            'single_point': self.single_point_crossover,
            'two_point': self.two_point_crossover,
            'uniform': self.uniform_crossover
        }[crossover_method]

        mutation_func = {
            'point': self.point_mutation,
            'inversion': self.inversion_mutation,
            'shift': self.shift_mutation
        }[mutation_method]

        for generation in range(self.generations):
            # Расчет приспособленности
            fitnesses = [self.fitness(ind) for ind in population]

            # Сохранение истории
            best_fitness = max(fitnesses)
            avg_fitness = sum(fitnesses) / len(fitnesses)
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)

            # Элитизм - сохраняем лучших особей
            elite_indices = np.argsort(fitnesses)[-self.elitism_count:]
            new_population = [population[i][:] for i in elite_indices]

            # Создание нового поколения
            while len(new_population) < self.population_size:
                # Отбор родителей
                parent1 = self.tournament_selection(population, fitnesses)
                parent2 = self.tournament_selection(population, fitnesses)

                # Скрещивание
                child1, child2 = crossover_func(parent1, parent2)

                # Мутация
                child1 = mutation_func(child1)
                child2 = mutation_func(child2)

                new_population.extend([child1, child2])

            population = new_population[:self.population_size]

        # Находим лучшую особь
        fitnesses = [self.fitness(ind) for ind in population]
        best_index = np.argmax(fitnesses)
        best_individual = population[best_index]
        best_fitness = fitnesses[best_index]

        return best_individual, best_fitness, best_fitness_history, avg_fitness_history


def brute_force_solution(products: List[Product], target_calories: float, target_protein: float,
                         target_fat: float, target_carbs: float, max_price: float, diet_size: int) -> Tuple[
    List[int], float]:
    #Полный перебор
    best_fitness = 0
    best_combination = None
    total_combinations = len(list(combinations(range(len(products)), diet_size)))
    print(f"Всего комбинаций для перебора: {total_combinations}")

    ga = GeneticAlgorithmDiet(products, target_calories, target_protein, target_fat, target_carbs, max_price, diet_size)

    evaluated = 0
    for combo in combinations(range(len(products)), diet_size):
        individual = [0] * len(products)
        for idx in combo:
            individual[idx] = 1

        fitness = ga.fitness(individual)
        if fitness > best_fitness:
            best_fitness = fitness
            best_combination = individual

        evaluated += 1
        if evaluated % 1000 == 0:
            print(f"Оценено {evaluated}/{total_combinations} комбинаций...")

    return best_combination, best_fitness


def create_real_products() -> List[Product]:
    #Создание реалистичных данных о продуктах
    products_data = [
        # Завтраки
        ("Овсянка (100г)", 389, 13, 7, 66, 206),
        ("Яйцо куриное (1шт)", 155, 13, 11, 1, 15),
        ("Эчпочмак", 265, 9, 4, 49, 82),
        ("Греческий йогурт (100г)", 59, 10, 0, 4, 100),
        ("Банан (1шт)", 105, 1, 0, 27, 24),
        ("Молоко 2.5% (200мл)", 104, 7, 5, 8, 50),
        ("Кофе с сахаром", 16, 0, 0, 4, 66),
        ("Сыр Чеддер (30г)", 113, 7, 9, 0, 88),
        ("Авокадо (половинка)", 160, 2, 15, 9, 132),
        ("Смузи ягодный (200мл)", 120, 2, 1, 28, 176),
        ("Творог 5% (100г)", 121, 17, 5, 3, 88),
        ("Куриная грудка (100г)", 165, 31, 4, 0, 264),
        ("Лосось (100г)", 208, 20, 13, 0, 440),
        ("Брокколи (100г)", 34, 3, 0, 7, 88),
        ("Рис коричневый (100г)", 111, 3, 1, 23, 66),
        ("Яблоко (1шт)", 95, 0, 0, 25, 33),
        ("Арахисовая паста (30г)", 188, 8, 16, 6, 100),
        ("Шпинат (100г)", 23, 3, 0, 4, 123),
        ("Киноа (100г)", 120, 4, 2, 21, 176),
        ("Орехи грецкие (30г)", 185, 4, 18, 4, 88),
        ("Огурец (100г)", 15, 1, 0, 4, 40),
        ("Помидор (100г)", 18, 1, 0, 4, 50),
        ("Перец болгарский (100г)", 31, 1, 0, 6, 70),
        ("Морковь (100г)", 41, 1, 0, 10, 25),
        ("Шампиньоны (100г)", 22, 3, 0, 3, 100),
        ("Капуста белокочанная (100г)", 25, 1, 0, 6, 20),
        ("Кефир 2.5% (200мл)", 100, 6, 5, 8, 60),
        ("Творог обезжиренный (100г)", 85, 18, 1, 1, 80),
        ("Сыр рикотта (100г)", 174, 11, 13, 3, 180),
        ("Молоко миндальное (200мл)", 30, 1, 2, 1, 120),
        ("Апельсин (1шт)", 62, 1, 0, 15, 35),
        ("Клубника (100г)", 32, 1, 0, 8, 150),
        ("Голубика (100г)", 57, 1, 0, 14, 250),
        ("Киви (1шт)", 42, 1, 0, 10, 45),
        ("Гречка (отварная, 100г)", 110, 4, 1, 21, 50),
        ("Макароны ц/з (отварные, 100г)", 124, 5, 1, 27, 80),
        ("Картофель (запеченый, 100г)", 93, 2, 0, 21, 30),
        ("Хлеб цельнозерновой (1 кусок)", 81, 4, 1, 14, 20),
        ("Булгур (отварной, 100г)", 83, 3, 0, 19, 75),
        ("Рис белый (отварной, 100г)", 130, 3, 0, 28, 60),
    ]

    return [Product(*data) for data in products_data]


def plot_results(experiment_results: Dict, brute_force_fitness: float = None):
    #Визуализация результатов экспериментов
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # График 1: Сравнение методов скрещивания
    for crossover in ['single_point', 'two_point', 'uniform']:
        key = f"{crossover}_point"
        if key in experiment_results:
            history = experiment_results[key]
            if 'best_fitness_history' in history:
                ax1.plot(history['best_fitness_history'], label=f'{crossover} crossover')

    if brute_force_fitness:
        ax1.axhline(y=brute_force_fitness, color='r', linestyle='--', label='Brute Force')

    ax1.set_title('Сравнение методов скрещивания\n(мутация: точечная)')
    ax1.set_xlabel('Поколение')
    ax1.set_ylabel('Лучшая приспособленность')
    ax1.legend()
    ax1.grid(True)

    # График 2: Сравнение методов мутации
    for mutation in ['point', 'inversion', 'shift']:
        key = f"single_point_{mutation}"
        if key in experiment_results:
            history = experiment_results[key]
            if 'best_fitness_history' in history:
                ax2.plot(history['best_fitness_history'], label=f'{mutation} mutation')

    if brute_force_fitness:
        ax2.axhline(y=brute_force_fitness, color='r', linestyle='--', label='Brute Force')

    ax2.set_title('Сравнение методов мутации\n(скрещивание: одноточечное)')
    ax2.set_xlabel('Поколение')
    ax2.set_ylabel('Лучшая приспособленность')
    ax2.legend()
    ax2.grid(True)

    # График 3: Средняя приспособленность
    for crossover in ['single_point', 'two_point', 'uniform']:
        key = f"{crossover}_point"
        if key in experiment_results:
            history = experiment_results[key]
            if 'avg_fitness_history' in history:
                ax3.plot(history['avg_fitness_history'], label=f'{crossover} crossover')

    ax3.set_title('Средняя приспособленность по поколениям')
    ax3.set_xlabel('Поколение')
    ax3.set_ylabel('Средняя приспособленность')
    ax3.legend()
    ax3.grid(True)

    # График 4: Сравнение конечных результатов
    methods = []
    final_fitness = []

    for key, result in experiment_results.items():
        methods.append(key.replace('_', '\n'))
        final_fitness.append(result['best_fitness'])

    if brute_force_fitness:
        methods.append('Brute\nForce')
        final_fitness.append(brute_force_fitness)

    bars = ax4.bar(methods, final_fitness, color=['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink'])
    ax4.set_title('Сравнение конечных результатов')
    ax4.set_ylabel('Финальная приспособленность')

    # Добавляем значения на столбцы
    for bar, value in zip(bars, final_fitness):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{value:.4f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.show()


def print_solution(products: List[Product], individual: List[int], fitness: float,
                   target_calories: float, target_protein: float, target_fat: float,
                   target_carbs: float, max_price: float):
    #Вывод информации о найденном решении
    ga = GeneticAlgorithmDiet(products, target_calories, target_protein, target_fat, target_carbs, max_price, 0)
    calories, protein, fat, carbs, price = ga.calculate_nutrition(individual)

    print("\n" + "=" * 60)
    print("НАЙДЕННЫЙ РАЦИОН:")
    print("=" * 60)

    selected_products = []
    for i, gene in enumerate(individual):
        if gene == 1:
            selected_products.append(products[i])

    for product in selected_products:
        print(f"• {product.name}")

    print("\nПИТАТЕЛЬНАЯ ЦЕННОСТЬ:")
    print(f"Калории: {calories:.1f} ккал (цель: {target_calories})")
    print(f"Белки: {protein:.1f} г (цель: {target_protein})")
    print(f"Жиры: {fat:.1f} г (цель: {target_fat})")
    print(f"Углеводы: {carbs:.1f} г (цель: {target_carbs})")
    print(f"Стоимость: {price:.2f} Руб (максимум: {max_price} Руб)")
    print(f"Приспособленность: {fitness:.4f}")
    print("=" * 60)


def main():
    products = create_real_products()

    # Параметры задачи
    TARGET_CALORIES = 600
    TARGET_PROTEIN = 34
    TARGET_FAT = 25
    TARGET_CARBS = 60
    MAX_PRICE = 800
    DIET_SIZE = 5

    # Параметры ГА
    POPULATION_SIZE = 100
    GENERATIONS = 150

    print("СОСТАВЛЕНИЕ ОПТИМАЛЬНОГО РАЦИОНА ПИТАНИЯ")
    print("=" * 50)
    print(
        f"Целевые значения: {TARGET_CALORIES} ккал, {TARGET_PROTEIN}г белка, {TARGET_FAT}г жиров, {TARGET_CARBS}г углеводов")
    print(f"Бюджет: {MAX_PRICE} Руб, Количество продуктов: {DIET_SIZE}")
    print(f"Всего продуктов доступно: {len(products)}")

    # Создание объекта генетического алгоритма
    ga = GeneticAlgorithmDiet(
        products=products,
        target_calories=TARGET_CALORIES,
        target_protein=TARGET_PROTEIN,
        target_fat=TARGET_FAT,
        target_carbs=TARGET_CARBS,
        max_price=MAX_PRICE,
        diet_size=DIET_SIZE,
        population_size=POPULATION_SIZE,
        generations=GENERATIONS
    )

    # Проведение экспериментов
    experiment_results = {}

    # Тестирование различных методов скрещивания
    print("\nЭКСПЕРИМЕНТЫ С МЕТОДАМИ СКРЕЩИВАНИЯ:")
    print("-" * 40)

    crossover_methods = ['single_point', 'two_point', 'uniform']
    for crossover in crossover_methods:
        print(f"Запуск с {crossover} crossover...")
        best_individual, best_fitness, best_history, avg_history = ga.run_algorithm(
            crossover_method=crossover,
            mutation_method='point'
        )

        key = f"{crossover}_point"
        experiment_results[key] = {
            'best_individual': best_individual,
            'best_fitness': best_fitness,
            'best_fitness_history': best_history,
            'avg_fitness_history': avg_history
        }

        print(f"  Лучшая приспособленность: {best_fitness:.4f}")

    # Тестирование различных методов мутации
    print("\nЭКСПЕРИМЕНТЫ С МЕТОДАМИ МУТАЦИИ:")
    print("-" * 40)

    mutation_methods = ['point', 'inversion', 'shift']
    for mutation in mutation_methods:
        print(f"Запуск с {mutation} mutation...")
        best_individual, best_fitness, best_history, avg_history = ga.run_algorithm(
            crossover_method='single_point',
            mutation_method=mutation
        )

        key = f"single_point_{mutation}"
        experiment_results[key] = {
            'best_individual': best_individual,
            'best_fitness': best_fitness,
            'best_fitness_history': best_history,
            'avg_fitness_history': avg_history
        }

        print(f"  Лучшая приспособленность: {best_fitness:.4f}")

    # Полный перебор
    print("\nЗАПУСК ПОЛНОГО ПЕРЕБОРА...")
    if len(products) <= 40:  # Ограничиваем для разумного времени выполнения
        start_time = time.time()
        brute_force_individual, brute_force_fitness = brute_force_solution(
            products, TARGET_CALORIES, TARGET_PROTEIN, TARGET_FAT, TARGET_CARBS, MAX_PRICE, DIET_SIZE
        )
        brute_force_time = time.time() - start_time
        print(f"Время выполнения полного перебора: {brute_force_time:.2f} сек")
        print(f"Лучшая приспособленность (полный перебор): {brute_force_fitness:.4f}")
    else:
        print("Слишком много продуктов для полного перебора")
        brute_force_fitness = None

    # Визуализация результатов
    print("\nВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ...")
    plot_results(experiment_results, brute_force_fitness)

    # Вывод лучшего решения
    best_method = max(experiment_results.keys(), key=lambda x: experiment_results[x]['best_fitness'])
    best_result = experiment_results[best_method]

    print(f"\nЛУЧШИЙ МЕТОД: {best_method}")
    print_solution(products, best_result['best_individual'], best_result['best_fitness'],
                   TARGET_CALORIES, TARGET_PROTEIN, TARGET_FAT, TARGET_CARBS, MAX_PRICE)

    if brute_force_fitness:
        print("\nСРАВНЕНИЕ С ПОЛНЫМ ПЕРЕБОРОМ:")
        print(f"Генетический алгоритм: {best_result['best_fitness']:.4f}")
        print(f"Полный перебор: {brute_force_fitness:.4f}")
        print(f"Эффективность: {(best_result['best_fitness'] / brute_force_fitness * 100):.1f}%")


if __name__ == "__main__":
    main()
