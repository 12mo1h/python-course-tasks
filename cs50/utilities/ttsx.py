import pyttsx3
engine = pyttsx3.init()
SX= input("enter text:")
engine.say(SX)
engine.runAndWait()