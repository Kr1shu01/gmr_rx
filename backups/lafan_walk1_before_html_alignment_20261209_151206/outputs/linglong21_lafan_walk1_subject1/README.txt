LAFAN1 walk1_subject1 -> LingLong2.1 20261126, 23 active DoF

JSON directory:
/home/rx01204/codeme/gmr/dataset/json/linglong21/lafan1_walk1_subject1

Exactly four AMP JSON motions:
walk_turn.json           source [3.5,39.5) s, 1440 frames, 36 s
backward.json            source [39.5,46.0) s, 260 frames, 6.5 s
walk_turn_mirror.json    mirrored walk/turn
backward_mirror.json     mirrored backward

Source is 30Hz; outputs are resampled to 40Hz at the original tempo.
FrameDuration=0.025, 83 columns, identical joint order/layout to Bao007.
Head and all wrist joints locked at zero; all three waist axes retained.
Each original segment starts at XY=0, yaw=0. Turns inside the clip remain.
Mirrors exchange left/right and reflect lateral position and orientation.
No cycle-boundary blending or video rendering is performed.

Run continuous preview in one MuJoCo window:
bash /home/rx01204/codeme/gmr/scripts/view_lafan1_walk1_subject1.sh

N/P: next/previous; 1-4: select; Space: pause; arrows: frame step;
R: restart clip; F: follow camera; K/L: speed; Q/Esc: quit.

Check loading without opening a GUI:
bash /home/rx01204/codeme/gmr/scripts/view_lafan1_walk1_subject1.sh --check

manifest.json records source/model hashes, cuts, geometry and mirror checks.
validation.json records independently verified FK and velocity fields.
The existing 14 Bao007 JSONs are preserved unchanged.
