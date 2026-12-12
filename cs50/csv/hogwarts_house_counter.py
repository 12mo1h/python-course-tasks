#مشروع count
import csv
#بيوت موجوده
houses = { 
    'Gryffindor': 0,
    'Hufflepuff': 0,   
    'Ravenclaw': 0,
    'Slytherin': 0
}
#قرأه الملف
with open('hogwarts.csv', mode ='r')as file:
    reader = csv.DictReader(file)
    for row in reader:
        house = row['House']  # افترض أن العمود الثاني يحتوي على أسماء البيوت
        if house in houses:
            houses[house] += 1
#طباعة النتائج
for house in houses:
    print(f"{house}: {houses[house]} students")
