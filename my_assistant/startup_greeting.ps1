Add-Type -AssemblyName System.Speech

$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer

$message = "Hello, partner. Shall we begin the day together?"

$speaker.Rate = 0
$speaker.Volume = 100

$speaker.Speak($message)

$speaker.Dispose()
