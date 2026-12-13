import numpy as np #operacje na maccierzach
import matplotlib.pyplot as plt #rysowanie wykresów
from itertools import combinations #łatwiejsze iterowanie
from collections import Counter #zliczanie etykiet

train_data = np.loadtxt('data3_train.csv', delimiter=',') #105 wierszy
test_data = np.loadtxt('data3_test.csv', delimiter=',')
X_train_full, y_train = train_data[:, :-1], train_data[:, -1].astype(int)
#X train full: tablica 4 cech dla danych treningowych
# y train etykiety
X_test_full, y_test = test_data[:, :-1], test_data[:, -1].astype(int)
#to samo dla danych testowych
feature_names = ['sepal length', 'sepal width', 'petal length', 'petal width']
class_names = ['setosa', 'versicolor', 'virginica']


def normalize_minmax(X_train, X_test):
    min_vals = X_train.min(axis=0)
    max_vals = X_train.max(axis=0)
    denom = np.where(max_vals - min_vals == 0, 1, max_vals - min_vals) #zapobieganie dzielenia przez 0
    X_train_norm = (X_train - min_vals) / denom
    X_test_norm = (X_test - min_vals) / denom #normalizacja wwzględem min/max z zbioru treningowego - zapobieganie wyciekowi danych
    return X_train_norm, X_test_norm

#klasyfikaca jednego przypadku
def knn_predict_one(X_train, y_train, x_test, k):
    distances = np.sqrt(np.sum((X_train - x_test) ** 2, axis=1)) #odleglosc euklidesowa od kazdego kwiatka
    sorted_indices = np.argsort(distances, stable=True) #sortowanie
    current_k = k
    while current_k >= 1: #rozwiazywanie remisów
        k_labels = y_train[sorted_indices[:current_k]] #k pierwszych sąsiadów
        counts = Counter(k_labels).most_common() #zliczanie ile razy wystapił kazdy gatunek
        if len(counts) == 1 or counts[0][1] > counts[1][1]: #sprawdzanie zwycięzcy
            return counts[0][0] #zrwacanie zwyciezcy
        current_k -= 1 #remis, to zmniejszamy k o 1

    return y_train[sorted_indices[0]]


def knn_predict(X_train, y_train, X_test, k):
    return np.array([knn_predict_one(X_train, y_train, x, k) for x in X_test]) #klasyfikacja całego zbioru na raz

#budowanie macierzy pomyłek
def confusion_matrix_custom(y_true, y_pred, num_classes=3):
    cm = np.zeros((num_classes, num_classes), dtype=int) #wypełnienie zerami
    for true_label, pred_label in zip(y_true, y_pred):#doliczaa do kazdej współrzednej macierzy 1
        cm[true_label, pred_label] += 1
    return cm #zwraca macierz wypelniona

#kompletne zadanie
def run_experiment(feature_indices, title):
    X_tr = X_train_full[:, feature_indices]
    X_te = X_test_full[:, feature_indices]

    X_tr_norm, X_te_norm = normalize_minmax(X_tr, X_te)

    k_values = list(range(1, 16))
    accuracies = []
    predictions = {}

    for k in k_values:
        y_pred = knn_predict(X_tr_norm, y_train, X_te_norm, k)
        acc = np.mean(y_pred == y_test) * 100.0
        accuracies.append(acc)
        predictions[k] = y_pred

    best_idx = int(np.argmax(accuracies))
    best_k = k_values[best_idx]
    best_acc = accuracies[best_idx]
    cm = confusion_matrix_custom(y_test, predictions[best_k])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(k_values, accuracies, marker='o', linestyle='-', color='tab:blue')
    axes[0].set_title(f'Skuteczność k-NN: {title}')
    axes[0].set_xlabel('Wartość k')
    axes[0].set_ylabel('Poprawnie sklasyfikowane [%]')
    axes[0].set_xticks(k_values)
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, linestyle='--', alpha=0.6)

    im = axes[1].imshow(cm, cmap='Blues')
    axes[1].set_title(f'Macierz pomyłek (najlepsze k = {best_k})')
    axes[1].set_xlabel('Wynik rozpoznania')
    axes[1].set_ylabel('Faktyczna klasa')
    axes[1].set_xticks(range(3))
    axes[1].set_yticks(range(3))
    axes[1].set_xticklabels(class_names)
    axes[1].set_yticklabels(class_names)

    for i in range(3):
        for j in range(3):
            color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            axes[1].text(j, i, str(cm[i, j]), ha='center', va='center', color=color, fontsize=12)

    plt.tight_layout()
    safe_title = title.replace(" ", "_").replace("+", "i")
    filename = f"wykres_{safe_title}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)



run_experiment([0, 1, 2, 3], "Wszystkie 4 cechy")

for pair in combinations(range(4), 2):
    pair_title = f"{feature_names[pair[0]]} + {feature_names[pair[1]]}"
    run_experiment(list(pair), pair_title)