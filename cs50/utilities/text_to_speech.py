# text to speech: types a sentence and the computer says it
import pyttsx3
engine = pyttsx3.init()
text = input("enter text: ")
engine.say(text)
engine.runAndWait()