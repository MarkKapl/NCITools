from ase.atoms import Atoms
from ase.calculators.gaussian import Gaussian
from ase.io.cube import read_cube_data
import numpy as np

bohr_to_angstrom = 0.52918

"""def calculate_electron_dens(atoms):

    atoms.calc = Gaussian(mem='4GB',
                    method='hf',
                    basis='6-31G',
                    scf='qc',
                    command='C:\G16W\g16w.exe Gaussian.com')

    return atoms.get_potential_energy()

molecule = Atoms('H2', [[0, 0, 0], [0, 0, 0.74]])
print(calculate_electron_dens(molecule))"""

def read_cube_file(file_path):
    """
    Чтение cube-файла и извлечение данных о электронной плотности и координатной сетке.

    Args:
        file_path (str): Путь к cube-файлу.

    Returns:
        atoms (ase.Atoms): Объект с атомами и их координатами.
        data (numpy.ndarray): Массив значений электронной плотности.
        grid_spacing (numpy.ndarray): Шаг сетки по осям x, y, z.
        origin (numpy.ndarray): Начало координатной сетки.
    """
    data, atoms = read_cube_data(file_path)

    with open(file_path, 'r') as cub:
        for _ in range(3):
            line = cub.readline()
        origin = np.array(line.split()[1:]).astype(float)

        grid_spacing = []
        for i in range(3):
            line = cub.readline()
            grid_spacing.append(line.split()[i + 1])
        grid_spacing = np.array(grid_spacing).astype(float)

    return atoms, data, grid_spacing, origin

from scipy.optimize import minimize
from scipy.ndimage import laplace

import numpy as np
from scipy.optimize import minimize

def find_critical_points(atoms, data, grid_spacing, origin, threshold=1e-8, scale_factor=0.0001, max_steps=1000):
    """
    Поиск критических точек типа (3, -3) методом градиентного спуска.

    Args:
        atoms (ase.Atoms): Объект с атомами.
        data (numpy.ndarray): Массив электронной плотности.
        grid_spacing (numpy.ndarray): Шаг сетки по осям x, y, z.
        origin (numpy.ndarray): Начало координатной сетки.
        threshold (float): Порог сходимости для нормы градиента.
        scale_factor (float): Коэффициент масштабирования шага.
        max_steps (int): Максимальное число итераций.

    Returns:
        critical_points (list): Список координат критических точек.
    """
    critical_points = []

    def compute_gradient(point):
        """Вычисляет градиент электронной плотности в точке point."""
        # Преобразуем координаты в индексы
        indexes = np.round(((point - origin) / grid_spacing)).astype(int)
        i, j, k = indexes

        # Проверяем, что индексы находятся в пределах массива
        if (i <= 0 or i >= data.shape[0] - 1 or
            j <= 0 or j >= data.shape[1] - 1 or
            k <= 0 or k >= data.shape[2] - 1):
            return np.zeros(3)  # Возвращаем нулевой градиент на границах

        # Центральная разностная схема для градиента
        grad_x = (data[i+1, j, k] - data[i-1, j, k]) / (2 * grid_spacing[0])
        grad_y = (data[i, j+1, k] - data[i, j-1, k]) / (2 * grid_spacing[1])
        grad_z = (data[i, j, k+1] - data[i, j, k-1]) / (2 * grid_spacing[2])

        return np.array([grad_x, grad_y, grad_z])

    for atom_pos in atoms.get_positions():
        # Начальное приближение — координаты атома
        current_position = atom_pos.copy()
        prev_norm = float('inf')

        for step in range(max_steps):
            grad = compute_gradient(current_position)
            norm = np.linalg.norm(grad)

            # Проверка на сходимость
            if norm < threshold or abs(prev_norm - norm) < threshold:
                critical_points.append(current_position)
                break

            prev_norm = norm

            # Обновляем позицию с учётом масштабирования шага
            current_position -= scale_factor * grad  # Градиентный спуск

            # Проверяем, что новая позиция внутри области определения
            if (np.any(current_position < origin) or
                np.any(current_position > origin + grid_spacing * np.array(data.shape))):
                break  # Выходим, если вышли за границы

    return critical_points

'''
def calculate_laplacian(data, grid_spacing):
    """
    Расчёт лапласиана электронной плотности.

    Args:
        data (numpy.ndarray): Массив значений электронной плотности.
        grid_spacing (numpy.ndarray): Шаг сетки по осям x, y, z.

    Returns:
        laplacian (numpy.ndarray): Массив значений лапласиана.
    """
    laplacian = np.zeros_like(data)
    for i in range(1, data.shape[0] - 1):
        for j in range(1, data.shape[1] - 1):
            for k in range(1, data.shape[2] - 1):
                laplacian[i, j, k] = (
                    (data[i+1, j, k] + data[i-1, j, k] - 2 * data[i, j, k]) / grid_spacing[0]**2 +
                    (data[i, j+1, k] + data[i, j-1, k] - 2 * data[i, j, k]) / grid_spacing[1]**2 +
                    (data[i, j, k+1] + data[i, j, k-1] - 2 * data[i, j, k]) / grid_spacing[2]**2
                )
    return laplacian

def calculate_energy_densities(data, grid_spacing):
    """
    Расчёт локальных плотностей кинетической и потенциальной энергии.

    Args:
        data (numpy.ndarray): Массив значений электронной плотности.
        grid_spacing (numpy.ndarray): Шаг сетки по осям x, y, z.

    Returns:
        kinetic_density (numpy.ndarray): Локальная плотность кинетической энергии.
        potential_density (numpy.ndarray): Локальная плотность потенциальной энергии.
    """
    kinetic_density = np.zeros_like(data)
    potential_density = np.zeros_like(data)

    for i in range(1, data.shape[0] - 1):
        for j in range(1, data.shape[1] - 1):
            for k in range(1, data.shape[2] - 1):
                # Градиент электронной плотности
                grad_x = (data[i+1, j, k] - data[i-1, j, k]) / (2 * grid_spacing[0])
                grad_y = (data[i, j+1, k] - data[i, j-1, k]) / (2 * grid_spacing[1])
                grad_z = (data[i, j, k+1] - data[i, j, k-1]) / (2 * grid_spacing[2])
                grad_magnitude_squared = grad_x**2 + grad_y**2 + grad_z**2

                # Локальная кинетическая энергия (приближённая формула)
                kinetic_density[i, j, k] = (3.0 / 10.0) * (3 * np.pi**2)**(2/3) * data[i, j, k]**(5/3) + \
                                           (1.0 / 72.0) * grad_magnitude_squared / data[i, j, k]

                # Локальная потенциальная энергия (приближённая формула)
                potential_density[i, j, k] = -data[i, j, k] * (3 * np.pi**2 * data[i, j, k])**(1/3)

    return kinetic_density, potential_density
'''
file_path = r"./ncitools/tests/graphene_ED.cub"  # Замените на путь к вашему cube-файлу
atoms, data, grid_spacing, origin = read_cube_file(file_path)

#print('atoms: ', atoms)
#print('data: ', data)
#print('grid_spacing: ', grid_spacing)
#print('origin: ', origin)

'''
# Поиск критических точек
critical_points = find_critical_points(data, grid_spacing, origin)

# Расчёт лапласиана
laplacian = calculate_laplacian(data, grid_spacing)

# Расчёт локальных плотностей энергии
kinetic_density, potential_density = calculate_energy_densities(data, grid_spacing)

# Вывод результатов для критических точек
for point in critical_points:
    i = int((point[0] - origin[0]) / grid_spacing[0])
    j = int((point[1] - origin[1]) / grid_spacing[1])
    k = int((point[2] - origin[2]) / grid_spacing[2])

    print(f"Критическая точка: {point}")
    print(f"Электронная плотность: {data[i, j, k]}")
    print(f"Лапласиан: {laplacian[i, j, k]}")
    print(f"Локальная кинетическая энергия: {kinetic_density[i, j, k]}")
    print(f"Локальная потенциальная энергия: {potential_density[i, j, k]}")
    print("---")
'''

print('atom ', atoms.get_positions()[0] / bohr_to_angstrom)
print('find_critical_points ', find_critical_points(atoms, data, grid_spacing, origin))