# Нейросетевое восстановление параметров радиоканала сетей 5G для задач позиционирования

<!-- Change `kisnikser/m1p-template` to `intsystems/your-repository`-->
[![License](https://badgen.net/github/license/SpiritMariets/ToAEstimationNN?color=green)](https://github.com/SpiritMariets/ToAEstimationNN/blob/main/LICENSE)
[![GitHub Contributors](https://img.shields.io/github/contributors/SpiritMariets/ToAEstimationNN)](https://github.com/SpiritMariets/ToAEstimationNN/graphs/contributors)
[![GitHub Issues](https://img.shields.io/github/issues-closed/SpiritMariets/ToAEstimationNN.svg?color=0088ff)](https://github.comSpiritMariets/ToAEstimationNN/issues)
[![GitHub Pull Requests](https://img.shields.io/github/issues-pr-closed/SpiritMariets/ToAEstimationNN.svg?color=7f29d6)](https://github.com/SpiritMariets/ToAEstimationNN/pulls)

<table>
    <tr>
        <td align="left"> <b> Author </b> </td>
        <td> Zaharov Alexander </td>
    </tr>
    <tr>
        <td align="left"> <b> Consultant </b> </td>
        <td> Ilya Sinilshchikov </td>
    </tr>
    <tr>
        <td align="left"> <b> Advisor </b> </td>
        <td> Ilya Sinilshchikov </td>
    </tr>
</table>

## Assets

- [LinkReview](LINKREVIEW.md)
- [Code](code)
- [Paper](paper/main.pdf)
- [Slides](slides/main.pdf)

## Abstract

Высокоточное позиционирование объектов в беспроводных сетях является важной задачей для развития автономного транспорта, промышленной автоматизации и умных устройств. Точная навигация затруднена многолучевым распространением, при котором сигнал отражается от зданий и окружающих препятствий. Цель работы --- нейросетевая оценка задержек отдельных лучей с возможностью обработки их переменного количества. Предлагаемый подход использует Transformer, преобразующий готовый комплексный канальный импульсный отклик (CIR), связанный с частотным откликом (CFR), в последовательность задержек. Число компонент определяется завершением выходной последовательности. Небольшая отдельная CNN оценивает отношение сигнал/шум (SNR) одним числом, а его обучаемый эмбеддинг вводится в кодировщик Transformer. Условие может поступать извне; при его отсутствии модель использует только CIR. Данные формируются в QuaDRiGa для пригородного сценария с кругом радиуса 3 км и шестью базовыми станциями в вершинах вписанного шестиугольника. Описаны обучение и протокол сравнения на одинаковых зашумлённых сигналах. При SNR 30 дБ базовый Transformer имеет F1 47,90%, вариант с оценённым SNR --- 49,50%, с известным SNR --- 50,40% против измеренных 45,71% у базового метода ESPRIT. Снижение OSPA для этих трёх вариантов составляет 2,75, 4,81 и 5,81% соответственно.

## Citation

If you find our work helpful, please cite us.
```BibTeX
@article{citekey,
    title={Title},
    author={Name Surname, Name Surname (consultant), Name Surname (advisor)},
    year={2026}
}
```

## Licence

Our project is MIT licensed. See [LICENSE](LICENSE) for details.
