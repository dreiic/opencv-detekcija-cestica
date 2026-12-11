# OpenCV domaći – detekcija feromagnetnih čestica

Program pronalazi čestice na mikroskopskim slikama i za svaku upisuje orijentisani
bounding box u CSV fajl (format iz postavke zadatka).

Rezultat na datim slikama: **mean_f1 = 0.654**

## Pokretanje

```
pip install -r requirements.txt
python detect.py images/ predictions/
python grade.py gt/ predictions/
```

Izlazni CSV fajlovi se nalaze u folderu `predictions/`.

## Kratak opis postupka

1. Slika se pretvori u sivu i doda se razlika R − G (čestice su crvenkaste), pa se oduzme
   jako zamućena slika da bi se izravnalo osvjetljenje.
2. Binarizacija Otsu pragom, zatim otvaranje, zatvaranje i popunjavanje malih rupa.
3. Tamne pukotine između čestica se nađu black-hat operacijom i uklone iz maske.
4. Čestice koje se dodiruju razdvajaju se postepenom erozijom: kad se dio maske raspadne
   na dva veća dijela, to su dvije čestice. Dijelovi se zatim dilatacijom vrate na pun oblik.
5. Za svaku česticu `cv2.minAreaRect` daje centar, stranice i ugao, a površina je broj piksela.

Parametri se nalaze na vrhu fajla `detect.py`.
