# specyfikacja #
N - ilosc punktow
n - wymiar(double)
K - ilosc klastrow

## update punktow ##
pierwszy krok algyrytmu mozna latwo zrownoleglic wzgledem N lub K jako, ze N >= K  N >= n to zrownoleglamy wzgledem N, czyli dla kazdego punktu w czasie o(K * n) sprawdzamy odleglosc od kazdego klastra, inkrementujemy jakis licznik zmian przynaleznosci, chyba ilosc takich zmian per petle jest << N, zatem atomicAdd nie powinien zwalniac za bardzo kernela, jesli bedzie zwalnial to sie pomysli.

## update punktow, optymalizacja algorytmem Elkana ##
za kazdym razem liczymy macierz odleglosci miedzy kazda para centroidow, wtedy jesli |punkt, jego centroid(i)| < min{odleglosc centroidow od centroida(i)} / 2, to ten punkt na pewno zostanie w swoim klastrze

## pamiec ##
AoS wydaje sie lepszy jak mamy rownoleglosc wzgledem N, bo w przypadku SoA wymiary tego samego punktu sa daleko od siebie w pamieci

## pre-computation ##
pierwsze klastry to K pierwszych punktow, musimy obliczyc clusterSums i clusterCount przed rozpoczeciem glownej petli

## update centroidow 1 o(1)? (zalezy od kolizji) ##
w programie trzymamy: points[N], clusters[K] , membership[N], clusterSums[K] , clusterCount[K] , dla kazdego punktu, jesli zmieni sie jego przynaleznosc z klastra i-tego na j-ty, robimy atomicAdd(clusterSums[j], point) oraz atomicSub(clusterSums[i], point), to samo dla clusterCount, czy tez robimy cos innego moze szybszego ale tez z pewna dodatkowa synchronizacja dla kazdej zmiany przynaleznosci. Nastepnie policzenie K dzialan mozna zrownoleglic wzgledem kazdego kernela.

## update centroidow 2 o(1) ##
jako, ze wykonywanie operacji dla kazdego punktu jest absolutnie rownolegle, mozna pomyslec nad rozbiciem punktow blisko siebie do roznych blokow, wtedy nie musimy nic synchronizowac, lub musimy synchronizowac duzo mniej, jednak nie wiem jak szybko mozna to zrobic, moze jakos dzielic na bloki wzgledem przynaleznosci do klastra, zeby robic punkty z jednego klastra na raz i wsrod tych punktow moze jakos szybko daloby sie je podzielic na kilka obszarow, bo punkty blisko siebie moga "zajac" update tego samego clusterSums

## wizualizacja ##
nie zastanawialem sie ale nie spodziewam sie problemow, ?pytanie? wizualizacja n > 3, jak to obsluzyc.
