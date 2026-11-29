import csv
import random
import numpy as np
from pathlib import Path
import time


# Parametrii problemei
nr_clienti = 125
depozit = 0
capacitate_kg = 1500


folder_proiect = Path(__file__).resolve().parent
fisier_clienti = folder_proiect / "date" / "clienti_selectati.csv"
fisier_distante = folder_proiect / "date" / "matrice_distante_km.csv"


# Parametrii algoritmului
dimensiune_populatie = 100  # nr de indivizi per generatie
nr_generatii = 1000
probabilitate_mutatie = 0.07
marime_turneu = 5          # cati indivizi se infrunta intr-un turneu
probabilitate_castig = 0.7   # sansa ca cel mai bun din turneu sa castige


# Citirea datelor
def citeste_cereri():
    cereri = []
    with open(fisier_clienti, encoding="utf-8-sig") as fisier:
        for rand in csv.DictReader(fisier):
            cereri.append(int(rand["cerere_kg"]))
    return cereri  # cereri[0] = 0 depozitului


cereri = citeste_cereri()
distante = np.loadtxt(fisier_distante, delimiter=",").tolist()


# Populatia initiala
def genereaza_individ():
    individ = list(range(1, nr_clienti + 1))
    random.shuffle(individ)
    return individ


def genereaza_populatie_initiala():
    return [genereaza_individ() for _ in range(dimensiune_populatie)]


# Impartire in rute (Split - Programare Dinamica)
def imparte_in_rute(individ):
    n = len(individ)
    distanta_minima = [float("inf")] * (n + 1)
    distanta_minima[0] = 0
    taietura = [0] * (n + 1)

    for start in range(n):
        incarcatura = 0
        distanta_dus = 0
        ultimul = depozit
        cost_pana_la_start = distanta_minima[start]

        for sfarsit in range(start, n):
            client = individ[sfarsit]
            incarcatura += cereri[client]
            if incarcatura > capacitate_kg:
                break

            distanta_dus += distante[ultimul][client]
            ultimul = client

            distanta_ruta = distanta_dus + distante[client][depozit]

            if cost_pana_la_start + distanta_ruta < distanta_minima[sfarsit + 1]:
                distanta_minima[sfarsit + 1] = cost_pana_la_start + distanta_ruta
                taietura[sfarsit + 1] = start

    # Reconstruim rutele mergand de la coada spre inceput
    rute = []
    sfarsit = n
    while sfarsit > 0:
        start = taietura[sfarsit]
        rute.append(individ[start:sfarsit])
        sfarsit = start
    rute.reverse()

    return rute, distanta_minima[n]


# Local Search: 2-opt pe o singura ruta (elimina auto-intersectarile)
def optimizeaza_ruta_2opt(ruta):
    if len(ruta) < 3:
        return ruta

    traseu = [depozit] + ruta + [depozit]
    imbunatatit = True

    while imbunatatit:
        imbunatatit = False
        for i in range(1, len(traseu) - 2):
            a, b = traseu[i - 1], traseu[i]
            for j in range(i + 1, len(traseu) - 1):
                c, d = traseu[j], traseu[j + 1]
                if distante[a][c] + distante[b][d] < distante[a][b] + distante[c][d] - 1e-6:
                    traseu[i:j + 1] = reversed(traseu[i:j + 1])
                    imbunatatit = True
                    break
            if imbunatatit:
                break

    return traseu[1:-1]


def calculeaza_distanta_ruta(ruta):
    if not ruta:
        return 0.0
    dist = distante[depozit][ruta[0]]
    for i in range(len(ruta) - 1):
        dist += distante[ruta[i]][ruta[i + 1]]
    dist += distante[ruta[-1]][depozit]
    return dist


# Evaluare memetica: Split -> 2-opt pe fiecare duba -> actualizare cromozom
def evalueaza_si_optimizeaza(individ):
    rute, _ = imparte_in_rute(individ)
    rute_optimizate = [optimizeaza_ruta_2opt(ruta) for ruta in rute]

    # Rescriem cromozomul cu ordinea imbunatatita (evolutie Lamarckiana)
    individ[:] = [client for ruta in rute_optimizate for client in ruta]

    distanta_totala = sum(calculeaza_distanta_ruta(ruta) for ruta in rute_optimizate)
    return distanta_totala


# Selectia (Turneu probabilist)
def alege_parinte_turneu(populatie, fitnessuri):
    participanti = random.sample(range(len(populatie)), marime_turneu)
    participanti.sort(key=lambda i: fitnessuri[i])  # cel mai bun primul

    for i in participanti[:-1]:
        if random.random() < probabilitate_castig:
            return populatie[i]
    return populatie[participanti[-1]]


# Crossover (Order Crossover - OX1)
def crossover(parinte1, parinte2):
    n = len(parinte1)
    stanga, dreapta = sorted(random.sample(range(n), 2))

    copil = [None] * n
    copil[stanga:dreapta] = parinte1[stanga:dreapta]

    segment_existent = set(parinte1[stanga:dreapta])
    ramasi = [client for client in parinte2 if client not in segment_existent]

    index = 0
    for pozitie in range(n):
        if copil[pozitie] is None:
            copil[pozitie] = ramasi[index]
            index += 1

    return copil


# Mutatie
def mutatie(individ):
    rezultat = individ.copy()
    if random.random() < probabilitate_mutatie:
        i, j = sorted(random.sample(range(len(rezultat)), 2))
        rezultat[i:j + 1] = reversed(rezultat[i:j + 1])
    return rezultat


def calculeaza_incarcatura(ruta):
    return sum(cereri[client] for client in ruta)


def verifica_solutia(rute):
    toti_clientii = []
    for ruta in rute:
        toti_clientii.extend(ruta)
    assert sorted(toti_clientii) == list(range(1, nr_clienti + 1)), "Clienți lipsă sau dubluri"

    for ruta in rute:
        incarcatura = calculeaza_incarcatura(ruta)
        assert incarcatura <= capacitate_kg, f"Capacitate depășită: {incarcatura} kg"


# GA Memetic
def ruleaza_algoritm(afiseaza_progres=False):
    populatie = genereaza_populatie_initiala()
    cel_mai_bun_individ = None
    cel_mai_bun_fitness = float("inf")

    istoric_bun = []
    istoric_medie = []

    for generatie in range(nr_generatii):
        fitnessuri = [evalueaza_si_optimizeaza(individ) for individ in populatie]

        # Pastram cel mai bun individ gasit vreodata (elitism)
        index_bun = min(range(len(fitnessuri)), key=lambda i: fitnessuri[i])
        if fitnessuri[index_bun] < cel_mai_bun_fitness:
            cel_mai_bun_fitness = fitnessuri[index_bun]
            cel_mai_bun_individ = populatie[index_bun].copy()

        istoric_bun.append(cel_mai_bun_fitness)
        istoric_medie.append(sum(fitnessuri) / len(fitnessuri))

        if afiseaza_progres and generatie % 50 == 0:
            print(f"Generația {generatie}: {cel_mai_bun_fitness:.2f} km (medie: {istoric_medie[-1]:.2f} km)")

        # Generatia noua incepe cu cel mai bun individ
        populatie_noua = [cel_mai_bun_individ.copy()]

        while len(populatie_noua) < dimensiune_populatie:
            parinte1 = alege_parinte_turneu(populatie, fitnessuri)
            parinte2 = alege_parinte_turneu(populatie, fitnessuri)

            copil1 = mutatie(crossover(parinte1, parinte2))
            copil2 = mutatie(crossover(parinte2, parinte1))

            populatie_noua.append(copil1)
            if len(populatie_noua) < dimensiune_populatie:
                populatie_noua.append(copil2)

        populatie = populatie_noua

    return cel_mai_bun_individ, istoric_bun, istoric_medie


def salveaza_raport_seed(folder_iesire, seed_curent, distanta_totala, rute, timp, istoric_bun, istoric_medie):
    fisier_seed = folder_iesire / f"seed_{seed_curent}.txt"

    with open(fisier_seed, "w", encoding="utf-8") as f:
        f.write("====================================================\n")
        f.write(f"RAPORT RULARE VRP (MEMETIC 2-OPT) - SEED: {seed_curent}\n")
        f.write("====================================================\n")
        f.write(f"Cel mai bun rezultat : {distanta_totala:.2f} km\n")
        f.write(f"Număr de dube        : {len(rute)}\n")
        f.write(f"Timp de execuție     : {timp:.1f} secunde\n")
        f.write(f"Parametri            : pop={dimensiune_populatie}, gen={nr_generatii}, "
                f"mut={probabilitate_mutatie}, turneu={marime_turneu}, "
                f"p_castig={probabilitate_castig}\n\n")

        f.write("--- REPARTIZAREA PACHETELOR PE DUBE ---\n")
        for nr_duba, ruta in enumerate(rute, start=1):
            kg_duba = calculeaza_incarcatura(ruta)
            km_duba = calculeaza_distanta_ruta(ruta)
            detalii_pachete = " -> ".join(f"Client {c} ({cereri[c]} kg)" for c in ruta)
            f.write(f"\nDubă {nr_duba}: {kg_duba} / {capacitate_kg} kg | Distanță: {km_duba:.2f} km | Clienți ({len(ruta)}): {ruta}\n")
            f.write(f"  Traseu detaliat: Depozit -> {detalii_pachete} -> Depozit\n")

        f.write("\n--- EVOLUȚIA PER GENERAȚIE ---\n")
        f.write("Generație | Cel mai bun (km) | Media populației (km)\n")
        f.write("-" * 52 + "\n")
        for gen in range(nr_generatii):
            f.write(f"{gen:<9} | {istoric_bun[gen]:<16.2f} | {istoric_medie[gen]:.2f}\n")


def ruleaza_20_seeduri_random():
    folder_iesire = folder_proiect / "rezultate_seeduri"
    folder_iesire.mkdir(exist_ok=True)

    # Lista fixa de 20 de seed-uri unice pentru testare comparabila
    lista_seeduri = [161, 108, 110, 147, 53, 56, 160, 61, 65, 8, 135, 27, 171, 118, 141, 12, 180, 77, 62, 7]
    total_seeduri = len(lista_seeduri)
    print(f"Seed-urile folosite pentru acest test ({total_seeduri}): {lista_seeduri}\n")

    rezultate_globale = []

    for index, seed_curent in enumerate(lista_seeduri, start=1):
        random.seed(seed_curent)

        start_timp = time.time()
        cel_mai_bun, istoric_bun, istoric_medie = ruleaza_algoritm(afiseaza_progres=False)
        timp = time.time() - start_timp

        rute, distanta_totala = imparte_in_rute(cel_mai_bun)
        verifica_solutia(rute)

        salveaza_raport_seed(folder_iesire, seed_curent, distanta_totala, rute, timp, istoric_bun, istoric_medie)
        rezultate_globale.append((seed_curent, distanta_totala, len(rute), timp))

        print(f"[{index:02d}/{total_seeduri}] Seed {seed_curent:<4} -> {distanta_totala:.2f} km | {len(rute)} dube | {timp:.1f}s (salvat în seed_{seed_curent}.txt)")

    # Sortam rezultatele ca sa vedem imediat topul seed-urilor
    rezultate_globale.sort(key=lambda x: x[1])
    distante_finale = [r[1] for r in rezultate_globale]
    cel_mai_bun_seed, min_km, dube_min, _ = rezultate_globale[0]

    print("\n====================================================")
    print(f"REZUMAT FINAL ({total_seeduri} SEED-URI)")
    print("====================================================")
    print(f"Cel mai bun seed : {cel_mai_bun_seed} ({min_km:.2f} km, {dube_min} dube)")
    print(f"Cel mai slab seed: {rezultate_globale[-1][0]} ({rezultate_globale[-1][1]:.2f} km)")
    print(f"Media distanțelor: {np.mean(distante_finale):.2f} km")
    print(f"Abaterea standard: {np.std(distante_finale):.2f} km")
    print(f"Toate fișierele au fost salvate în: {folder_iesire}")


if __name__ == "__main__":
    ruleaza_20_seeduri_random()