# P31-A. GC3: корректность расписаний

**Проектное задание:** [P31-A. GC3: корректность расписаний](https://distsys.ru/osukhoroslov/nis2/src/branch/main/project-tasks/p31-a-gc3-correctness.md)

**Участники:**

- Елисеев Владислав
- Малков Максим
- Некрасов Станислав

## Сокращённый запуск

Можно использовать быстрый способ запуска, не настраивая окружение отдельно, запустив из корня репозитория команду:

```sh
src/scripts/run_example.sh
```

Для этого необходимы операционная система Linux или macOS, Git и Python 3.12+, доступный в `PATH` как `python3` и поддерживающий `-m pip` и `-m venv`.

Также можно использовать ручной вариант запуска, описанный ниже.

### Окружение

Работоспособность проверялась на Python 3.12. Установить зависимости можно командой из корня репозитория:

```sh
python -m pip install .
```

Или использовать Nix dev shell:

```sh
nix develop
```

### Запуск примера

Для проверки работы библиотеки мы использовали библиотечную реализацию алгоритма кольцевого AllReduce на 2 GPU. Код примера находится в [src/examples/ring_allreduce.py](src/examples/ring_allreduce.py).

Запуск:

```sh
python src/examples/ring_allreduce.py
```

Результат сохраняется в файл `output.xml`. Его сохранённая копия доступна в [artifacts/example/ring_allreduce_2.xml](artifacts/example/ring_allreduce_2.xml).

## Запуск тестов

Тесты можно запустить из корня репозитория в Nix-окружении:

```sh
nix develop --command python3 -m pytest -q
```

Для запуска без Nix сначала нужно установить тестовые зависимости:

```sh
python3 -m pip install '.[test]'
python3 -m pytest -q
```

## Навигация

- [Описание проекта](nis/project.md)
- [План эксперимента](nis/experiment-plan.md)
- [Контрольная точка 1](nis/checkpoints/01.md)
- [Контрольная точка 2](nis/checkpoints/02.md)
- [Контрольная точка 3](nis/checkpoints/03.md)
- [Состояние проекта](nis/status.md)
- [Результаты](nis/results.md)
- [Финальная версия](nis/final.md)
- Код: [src/](src/)
- Тесты: [tests/](tests/)
- Данные: [путь или описание внешнего хранилища]
