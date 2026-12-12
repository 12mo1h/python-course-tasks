#مشروع count
import csv
from pathlib import Path
#بيوت موجوده
houses = { 
    'Gryffindor': 0,
    'Hufflepuff': 0,   
    'Ravenclaw': 0,
    'Slytherin': 0
}
#قرأه الملف
with open(Path(__file__).resolve().parent / 'hogwarts.csv', mode='r', encoding='utf-8')as file:
    reader = csv.DictReader(file)
    for row in reader:
        house = row['House']  # افترض أن العمود الثاني يحتوي على أسماء البيوت
        if house in houses:
            houses[house] += 1
#طباعة النتائج
for house in houses:
    print(f"{house}: {houses[house]} students")
