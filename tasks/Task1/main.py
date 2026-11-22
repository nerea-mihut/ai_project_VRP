import csv
import random
import numpy as np
from pathlib import Path

# Parametrii problemei
nr_clienti = 125
nr_noduri = 126
capacitate_kg = 1500

# Parametrii algoritmului
probabilitate_mutatie = 5
nr_generatii = 1000
dim_populatie = 100  # nr de indivizi per generatie

# Căile către fișierele generate de environment.py
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "date"
CLIENTS_FILE = DATA_DIR / "clienti_selectati.csv"
MATRIX_FILE = DATA_DIR / "matrice_distante_km.csv"


def incarca_date():
    cereri = {}
    with CLIENTS_FILE.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            id_client = int(row["id"])
            cereri[id_client] = int(row["cerere_kg"])

    matrice_distante = np.loadtxt(MATRIX_FILE, delimiter=",")
    return cereri, matrice_distante


def genereaza_individ():
    # O permutare a clientilor de la 1 la 125
    individ = list(range(1, nr_clienti + 1))
    random.shuffle(individ)
    return individ


def genereaza_populatie_initiala():
    populatie = []
    for _ in range(dim_populatie):
        populatie.append(genereaza_individ())
    return populatie


def decodifica_rute(individ, cereri):
    rute = []
    ruta_curenta = []
    incarcare_curenta = 0

    for client in individ:
        cerere = cereri[client]
        if incarcare_curenta + cerere <= capacitate_kg:
            ruta_curenta.append(client)
            incarcare_curenta += cerere
        else:
            rute.append(ruta_curenta)
            ruta_curenta = [client]
            incarcare_curenta = cerere

    if ruta_curenta:
        rute.append(ruta_curenta)

    return rute


def fitness(individ, cereri, matrice_distante):
    rute = decodifica_rute(individ, cereri)
    distanta_totala = 0

    for ruta in rute:
        primul_client = ruta[0]
        distanta_totala = distanta_totala + matrice_distante[0][primul_client]  # De la depozit la primul client
        for i in range(len(ruta) - 1):
            client_curent = ruta[i]
            client_urmator = ruta[i + 1]
            distanta_totala = distanta_totala + matrice_distante[client_curent][client_urmator]  # De la client la client
        ultimul_client = ruta[-1]
        distanta_totala = distanta_totala + matrice_distante[ultimul_client][0]  # De la ultimul client înapoi la depozit
    return distanta_totala


def selectie_ruleta(populatie, scoruri):
    calitati = [1 / scor for scor in scoruri]
    suma_calitati = sum(calitati)
    parinti = []

    for _ in range(2):
        prag = random.uniform(0, suma_calitati)
        acumulator = 0
        for i in range(len(populatie)):
            acumulator = acumulator + calitati[i]
            if acumulator >= prag:
                parinti.append(populatie[i])
                break
    return parinti


def recombinare(parinti):
    p1, p2 = parinti
    lungime = len(p1)

    a, b = sorted(random.sample(range(lungime), 2))
    segment_p1 = p1[a:b]
    rest_p2 = [client for client in p2 if client not in segment_p1]
    c1 = rest_p2[:a] + segment_p1 + rest_p2[a:]

    segment_p2 = p2[a:b]
    rest_p1 = [client for client in p1 if client not in segment_p2]
    c2 = rest_p1[:a] + segment_p2 + rest_p1[a:]
    return c1, c2


def mutatie(generatie_noua):
    for individ in generatie_noua:
        if random.randint(1, 100) <= probabilitate_mutatie:
            idx1, idx2 = random.sample(range(len(individ)), 2)
            # Interschimbăm cei doi clienți
            individ[idx1], individ[idx2] = individ[idx2], individ[idx1]
    return generatie_noua


# --- EXECUTIA ALGORITMULUI GENETIC ---
cereri, matrice_distante = incarca_date()
populatie = genereaza_populatie_initiala()

for gen in range(nr_generatii):
    # Calculăm fitness-ul (distanța în km) pentru fiecare individ din generația curentă
    scoruri = [fitness(ind, cereri, matrice_distante) for ind in populatie]

    print(f"Generatia {gen:3d} | Cel mai bun: {min(scoruri):.2f} km | Medie: {sum(scoruri) / len(scoruri):.2f} km")

    # Creăm noua generație prin selecție și recombinare
    generatie_noua = []
    for _ in range(dim_populatie // 2):
        parinti = selectie_ruleta(populatie, scoruri)
        c1, c2 = recombinare(parinti)
        generatie_noua.extend([c1, c2])

    # Aplicăm mutația
    generatie_noua = mutatie(generatie_noua)

    # Supraviețuirea (păstrăm cei mai buni 100 de indivizi din părinți + copii)
    populatie.extend(generatie_noua)
    populatie = sorted(populatie, key=lambda ind: fitness(ind, cereri, matrice_distante))
    populatie = populatie[:dim_populatie]

# --- AFISAREA SOLUTIEI FINALE ---
cel_mai_bun = populatie[0]
distanta_finala = fitness(cel_mai_bun, cereri, matrice_distante)
rute_finale = decodifica_rute(cel_mai_bun, cereri)

print("\n" + "=" * 60)
print(f"SOLUTIA OPTIMA DUPA {nr_generatii} GENERATII:")
print(f"Distanta totala minima: {distanta_finala:.2f} km | Dube folosite: {len(rute_finale)}")
print("=" * 60)

for nr_duba, ruta in enumerate(rute_finale, start=1):
    greutate = sum(cereri[c] for c in ruta)
    print(f"Duba {nr_duba:2d} ({greutate:4d}/{capacitate_kg} kg): {[0] + ruta + [0]}")