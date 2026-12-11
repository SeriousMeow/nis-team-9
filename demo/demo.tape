# Run from the repository root:
#   vhs demo/demo.tape -o demo/demo.mp4
#   vhs demo/demo.tape -o demo/demo.gif

Require python3
Require ffmpeg

Output demo/demo.mp4

Set Shell "bash"
Set FontFamily "Menlo"
Set FontSize 15
Set Width 1400
Set Height 900
Set Padding 20
Set Margin 20
Set MarginFill "#171717"
Set BorderRadius 10
Set WindowBar "Colorful"
Set WindowBarSize 32
Set Framerate 30
Set TypingSpeed 35ms
Set PlaybackSpeed 1.0

Hide
Type "export PS1='\['$(tput setaf 12)'> '$(tput sgr0)'\]'"
Enter
Type "clear"
Enter
Show
Sleep 500ms

Type "source src/scripts/setup_venv.sh"
Enter
Sleep 3s
Hide
Sleep 150s
Show
Sleep 1s

Type "python -m pip install -q pytest"
Enter
Sleep 4s

Type "python -m pip check"
Enter
Sleep 3s

Type "python src/scripts/generate_experiments.py"
Enter
Sleep 5s

Type "head -n 14 artifacts/experiments/algorithms/ring_n4.xml"
Enter
Sleep 5s

Type "python -m pytest -q"
Enter
Sleep 5s

Type "python -m src.main list"
Enter
Sleep 4s

Type "python -m src.main run"
Enter
Sleep 6s

Type "python -m src.main run --format json --report artifacts/reports/demo.json"
Enter
Sleep 3s

Type "python -m json.tool artifacts/reports/demo.json | head -n 30"
Enter
Sleep 6s

Sleep 2s
