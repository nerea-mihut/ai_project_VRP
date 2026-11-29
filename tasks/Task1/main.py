import csv
import random
import numpy as np
from pathlib import Path
import time

# Parametrii problemei
nr_rulari = 1
nr_clienti = 125
nr_noduri = 126
depozit = 0
capacitate_kg = 1500


folder_proiect = Path(__file__).resolve().parent
fisier_clienti = folder_proiect / "date" / "clienti_selectati.csv"
fisier_distante = folder_proiect / "date" / "matrice_distante_km.csv"


# Parametrii algoritmului

dimensiune_populatie = 100  # nr de indivizi per generatie
nr_generatii = 1000
probabilitate_mutatie = 0.07
puterea_ruleta = 10
dim_lista_ruleta = 1000
seed = 44
#citirea datelor 

def citeste_cereri():
    cereri = []
    with open(fisier_clienti, encoding="utf-8-sig") as fisier:
       for rand in csv.DictReader(fisier):
            cereri.append(int(rand["cerere_kg"]))  
    return cereri  #cereri[0] = 0 depozitului

cereri = citeste_cereri()
distante = np.loadtxt(fisier_distante, delimiter=",")


#populatia initiala

def genereaza_individ():
    individ = list(range(1, nr_clienti + 1))
    random.shuffle(individ)
    return individ


def genereaza_populatie_initiala():
    populatie = []
    for _ in range(dimensiune_populatie):
        populatie.append(genereaza_individ())
    return populatie


#impartire in rute (split)
#unde taie dubele lista? Bucla start spune unde incepe un tir nou
#bucla sfarsit spune cati clienti la rand ia tirul acela, cat timp incap in 1500 kg
# cand nu mai incap, break opreste extinderea

def imparte_in_rute(individ):
   #primeste ordinea clientilor si intoarce (rute, distanta_totala)
    n = len(individ)
    distanta_minima = [float("inf")] * (n + 1)
    distanta_minima[0] = 0
    taietura = [0] * (n + 1)

    for start in range(n):
        incarcatura = 0
        distanta_dus = 0
        ultimul = depozit

        for sfarsit in range(start, n):
            client = individ[sfarsit]
            incarcatura += cereri[client]
            if incarcatura > capacitate_kg:
                break

            # drumul spre client, de la ultimul punct vizitat (la inceput: depozitul)
            distanta_dus += distante[ultimul][client] #se reseteaza la 0 la fiecare start pt ca incepe un tir nou care pleaca din depozit
            ultimul = client

            # ruta completa: drumul de pana aici + intoarcerea la depozit
            distanta_ruta = distanta_dus + distante[client][depozit] #distanta dus + intoracerea inapoi la depozit

            if distanta_minima[start] + distanta_ruta < distanta_minima[sfarsit + 1]:
                distanta_minima[sfarsit + 1] = distanta_minima[start] + distanta_ruta
                taietura[sfarsit + 1] = start

    # reconstruim rutele mergand de la coada spre început
    rute = []
    sfarsit = n
    while sfarsit > 0:
        start = taietura[sfarsit]
        rute.append(individ[start:sfarsit])
        sfarsit = start
    rute.reverse()

    return rute, distanta_minima[n]
    
def calculeaza_fittness(individ):
    rute, distanta_totala = imparte_in_rute(individ)
    return distanta_totala


#selectia

def ruleta (populatie, fitnessuri):
    #distanta mica => scor mare
    medie = sum(fitnessuri) / len(fitnessuri)

    scoruri = []
    for fitness in fitnessuri:
        scoruri.append((fitness / medie) ** (-puterea_ruleta))

    total = sum(scoruri)

    #fiecare individ apare in lista proprotional procentului lui

    lista = []

    for individ, scor in zip(populatie, scoruri):
        procent = scor / total
        aparitii = max(1, round(procent* dim_lista_ruleta))

        for _ in range(aparitii):
            lista.append(individ)
    
    return lista


#crossover

def crossover(parinte1, parinte2):
    n = len(parinte1)
    stanga, dreapta = sorted(random.sample(range(n), 2))

    copil = [None] * n
    copil[stanga:dreapta] = parinte1[stanga:dreapta]

    #clientii din p2 care nu sunt deja in copil

    ramasi = []
    for client in parinte2:
        if client not in parinte1[stanga:dreapta]:
            ramasi.append(client)

    index = 0
    for pozitie in range(n):
        if copil[pozitie] is None:
            copil[pozitie] = ramasi[index]
            index += 1

    return copil 


#mutatie

def mutatie(individ):
    if random.random() < probabilitate_mutatie:
        i, j = sorted(random.sample(range(len(individ)), 2))
        individ[i:j + 1] = reversed(individ[i:j + 1])
    return individ


def calculeaza_incarcatura(ruta):
    incarcatura = 0
    for client in ruta:
        incarcatura += cereri[client]
    return incarcatura


def verifica_solutia(rute):
    toti_clientii = []
    for ruta in rute:
        toti_clientii.extend(ruta)
    assert sorted(toti_clientii) == list(range(1, nr_clienti + 1)), "clienți lipsa sau dubluri"

    for ruta in rute:
        incarcatura = calculeaza_incarcatura(ruta)
        assert incarcatura <= capacitate_kg, f"capacitate depasita: {incarcatura} kg"



# GA

def ruleaza_algoritm(afiseaza_progres=True):
    populatie = genereaza_populatie_initiala()
    cel_mai_bun_individ = None
    cel_mai_bun_fitness = float("inf")

    istoric_bun = []
    istoric_medie = []

    for generatie in range(nr_generatii):
        fitnessuri = []
        for individ in populatie:
            fitnessuri.append(calculeaza_fittness(individ))

        # pastram cel mai bun individ gasit vreodata
        index_bun = fitnessuri.index(min(fitnessuri))
        if fitnessuri[index_bun] < cel_mai_bun_fitness:
            cel_mai_bun_fitness = fitnessuri[index_bun]
            cel_mai_bun_individ = populatie[index_bun].copy()

        istoric_bun.append(cel_mai_bun_fitness)
        istoric_medie.append(sum(fitnessuri) / len(fitnessuri))

        if afiseaza_progres and generatie % 50 == 0:
            print(f"Generația {generatie}: {cel_mai_bun_fitness:.2f} km")

        lista_ruleta = ruleta(populatie, fitnessuri)

        # generatia noua incepe cu cel mai bun individ
        populatie_noua = [cel_mai_bun_individ.copy()]

        while len(populatie_noua) < dimensiune_populatie:
            parinte1, parinte2 = random.sample(lista_ruleta, 2)

            copil1 = mutatie(crossover(parinte1, parinte2))
            copil2 = mutatie(crossover(parinte2, parinte1))

            populatie_noua.append(copil1)
            if len(populatie_noua) < dimensiune_populatie:
                populatie_noua.append(copil2)

        populatie = populatie_noua

    return cel_mai_bun_individ, istoric_bun, istoric_medie




# experiment: ruleaza algoritmul de mai multe ori si salveaza rezultatele


def ruleaza_experiment():
    folder_rezultate = folder_proiect / "rezultate"
    folder_rezultate.mkdir(exist_ok=True)

    nume = f"putere{puterea_ruleta}_mutatie{probabilitate_mutatie}"
    fisier_rulari = folder_rezultate / f"rulari_{nume}.csv"
    fisier_istoric = folder_rezultate / f"istoric_{nume}.csv"
    fisier_solutie = folder_rezultate / f"cea_mai_buna_solutie_{nume}.txt"

    distante_finale = []
    cea_mai_buna_distanta = float("inf")
    cele_mai_bune_rute = None

    with open(fisier_rulari, "w", newline="", encoding="utf-8") as f_rulari, \
         open(fisier_istoric, "w", newline="", encoding="utf-8") as f_istoric:

        scriitor_rulari = csv.writer(f_rulari)
        scriitor_istoric = csv.writer(f_istoric)

        scriitor_rulari.writerow([
            "rulare", "seed", "distanta_km", "nr_dube", "timp_secunde",
            "puterea_ruleta", "probabilitate_mutatie",
            "nr_generatii", "dimensiune_populatie",
        ])
        scriitor_istoric.writerow([
            "rulare", "generatie", "cel_mai_bun_km", "medie_populatie_km",
        ])

        for rulare in range(1, nr_rulari + 1):
            random.seed(seed)

            start_timp = time.time()
            cel_mai_bun, istoric_bun, istoric_medie = ruleaza_algoritm(afiseaza_progres=False)
            timp = time.time() - start_timp

            rute, distanta_totala = imparte_in_rute(cel_mai_bun)
            verifica_solutia(rute)

            scriitor_rulari.writerow([
                rulare, seed, round(distanta_totala, 2), len(rute), round(timp, 1),
                puterea_ruleta, probabilitate_mutatie,
                nr_generatii, dimensiune_populatie,
            ])
            for generatie in range(nr_generatii):
                scriitor_istoric.writerow([
                    rulare, generatie,
                    round(istoric_bun[generatie], 2),
                    round(istoric_medie[generatie], 2),
                ])

            # scriem pe disc dupa fiecare rulare, ca sa nu pierdem nimic daca opresti programul
            f_rulari.flush()
            f_istoric.flush()

            distante_finale.append(distanta_totala)
            if distanta_totala < cea_mai_buna_distanta:
                cea_mai_buna_distanta = distanta_totala
                cele_mai_bune_rute = rute

            print(f"Rularea {rulare}/{nr_rulari}: {distanta_totala:.2f} km, {len(rute)} dube, {timp:.0f} secunde")

    with open(fisier_solutie, "w", encoding="utf-8") as fisier:
        fisier.write(f"Distanță totală: {cea_mai_buna_distanta:.2f} km\n")
        fisier.write(f"Număr de dube: {len(cele_mai_bune_rute)}\n")
        for numar, ruta in enumerate(cele_mai_bune_rute, start=1):
            fisier.write(f"Dubă {numar}: {calculeaza_incarcatura(ruta)} kg -> {ruta}\n")

    print("\n--- REZUMAT ---")
    print(f"Cea mai bună: {min(distante_finale):.2f} km")
    print(f"Cea mai slabă: {max(distante_finale):.2f} km")
    print(f"Media: {np.mean(distante_finale):.2f} km")
    print(f"Abaterea standard: {np.std(distante_finale):.2f} km")
    print(f"Fișiere salvate în: {folder_rezultate}")

    # program principal


def main():
    random.seed(seed)

    cel_mai_bun, istoric_bun, istoric_medie = ruleaza_algoritm()
    rute, distanta_totala = imparte_in_rute(cel_mai_bun)
    verifica_solutia(rute)

    print(f"\nDistanță totală: {distanta_totala:.2f} km")
    print(f"Număr de dube: {len(rute)}")
    for numar, ruta in enumerate(rute, start=1):
        print(f"Dubă {numar}: {calculeaza_incarcatura(ruta)} kg -> {ruta}")
    
ruleaza_experiment()import csv
import random
import numpy as np
from pathlib import Path
import time

# Parametrii problemei
nr_clienti = 125
nr_noduri = 126
depozit = 0
capacitate_kg = 1500

folder_proiect = Path(__file__).resolve().parent
fisier_clienti = folder_proiect / "date" / "clienti_selectati.csv"
fisier_distante = folder_proiect / "date" / "matrice_distante_km.csv"

# Parametrii algoritmului
dimensiune_populatie = 100  # nr de indivizi per generatie
nr_generatii = 1000
probabilitate_mutatie = 0.07
puterea_ruleta = 10
nr_seeduri = 20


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


def calculeaza_fitness(individ):
    _, distanta_totala = imparte_in_rute(individ)
    return distanta_totala


# Selectia (Ruleta)
def calculeaza_scoruri_ruleta(fitnessuri):
    medie = sum(fitnessuri) / len(fitnessuri)
    return [(fitness / medie) ** (-puterea_ruleta) for fitness in fitnessuri]


def alege_parinti_ruleta(populatie, scoruri):
    idx1, idx2 = random.choices(range(len(populatie)), weights=scoruri, k=2)
    if idx1 == idx2 and len(populatie) > 1:
        idx2 = random.choices(range(len(populatie)), weights=scoruri, k=1)[0]
    return populatie[idx1], populatie[idx2]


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


def calculeaza_distanta_ruta(ruta):
    if not ruta:
        return 0.0
    dist = distante[depozit][ruta[0]]
    for i in range(len(ruta) - 1):
        dist += distante[ruta[i]][ruta[i + 1]]
    dist += distante[ruta[-1]][depozit]
    return dist


def verifica_solutia(rute):
    toti_clientii = []
    for ruta in rute:
        toti_clientii.extend(ruta)
    assert sorted(toti_clientii) == list(range(1, nr_clienti + 1)), "Clienți lipsă sau dubluri"

    for ruta in rute:
        incarcatura = calculeaza_incarcatura(ruta)
        assert incarcatura <= capacitate_kg, f"Capacitate depășită: {incarcatura} kg"


# GA
def ruleaza_algoritm(afiseaza_progres=False):
    populatie = genereaza_populatie_initiala()
    cel_mai_bun_individ = None
    cel_mai_bun_fitness = float("inf")

    istoric_bun = []
    istoric_medie = []

    for generatie in range(nr_generatii):
        fitnessuri = [calculeaza_fitness(individ) for individ in populatie]

        # Pastram cel mai bun individ gasit vreodata (elitism)
        index_bun = min(range(len(fitnessuri)), key=lambda i: fitnessuri[i])
        if fitnessuri[index_bun] < cel_mai_bun_fitness:
            cel_mai_bun_fitness = fitnessuri[index_bun]
            cel_mai_bun_individ = populatie[index_bun].copy()

        istoric_bun.append(cel_mai_bun_fitness)
        istoric_medie.append(sum(fitnessuri) / len(fitnessuri))

        if afiseaza_progres and generatie % 50 == 0:
            print(f"Generația {generatie}: {cel_mai_bun_fitness:.2f} km (medie: {istoric_medie[-1]:.2f} km)")

        scoruri = calculeaza_scoruri_ruleta(fitnessuri)

        # Generatia noua incepe cu cel mai bun individ
        populatie_noua = [cel_mai_bun_individ.copy()]

        while len(populatie_noua) < dimensiune_populatie:
            parinte1, parinte2 = alege_parinti_ruleta(populatie, scoruri)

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
        f.write(f"RAPORT RULARE VRP - SEED: {seed_curent}\n")
        f.write("====================================================\n")
        f.write(f"Cel mai bun rezultat : {distanta_totala:.2f} km\n")
        f.write(f"Număr de dube        : {len(rute)}\n")
        f.write(f"Timp de execuție     : {timp:.1f} secunde\n")
        f.write(f"Parametri            : pop={dimensiune_populatie}, gen={nr_generatii}, "
                f"mut={probabilitate_mutatie}, putere_ruleta={puterea_ruleta}\n\n")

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

    # Generam 20 de seed-uri random unice intre 1 si 9999
    lista_seeduri = random.sample(range(1, 10000), nr_seeduri)
    print(f"Seed-urile generate pentru acest test: {lista_seeduri}\n")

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

        print(f"[{index:02d}/{nr_seeduri}] Seed {seed_curent:<4} -> {distanta_totala:.2f} km | {len(rute)} dube | {timp:.1f}s (salvat în seed_{seed_curent}.txt)")

    # Sortam rezultatele ca sa vedem imediat topul seed-urilor
    rezultate_globale.sort(key=lambda x: x[1])
    distante = [r[1] for r in rezultate_globale]
    cel_mai_bun_seed, min_km, dube_min, _ = rezultate_globale[0]

    print("\n====================================================")
    print("REZUMAT FINAL (20 SEED-URI RANDOM)")
    print("====================================================")
    print(f"Cel mai bun seed : {cel_mai_bun_seed} ({min_km:.2f} km, {dube_min} dube)")
    print(f"Cel mai slab seed: {rezultate_globale[-1][0]} ({rezultate_globale[-1][1]:.2f} km)")
    print(f"Media distanțelor: {np.mean(distante):.2f} km")
    print(f"Abaterea standard: {np.std(distante):.2f} km")
    print(f"Toate fișierele au fost salvate în: {folder_iesire}")


if __name__ == "__main__":
    ruleaza_20_seeduri_random()