# Nritta Mirror

A Bharatanatyam practice helper that uses your camera.
It names your mudra and checks your posture while you dance.

**Try it:** https://gayatri1085.github.io/nritta-/

## What it does
- Recognises single-hand and two-hand mudras (not all of them yet)
- Checks your knees, back, shoulders, hips and arms
- Checks Araimandi, Samapada, Muzhumandi and Natyarambham
- Gives you a practice score and optional voice tips
- Lets you save your own correct pose and compare against it

## How to use
1. Open the link and press **Start camera**.
2. Allow camera access.
3. Stand so your whole body can be seen, in good light.
4. Choose your leg and arm position, then dance!

## Run on your computer
    python -m http.server 8000

Then open http://localhost:8000

## Built with
HTML, JavaScript, Python, MediaPipe and scikit-learn

## Good to know
- It does not replace a guru.
- The posture angles are estimates, not official standards.
- It checks poses, not rhythm or full dance steps.
- It may sometimes get a mudra wrong.

## Credits
Mudra data: Bharatanatyam Mudra Dataset by Jisha Raj R and co-authors
https://github.com/jisharajr/Bharatanatyam-Mudra-Dataset (CC BY-SA 4.0)
