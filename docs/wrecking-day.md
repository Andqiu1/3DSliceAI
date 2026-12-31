# The wrecking day

Another group told us what would make the game more fun: **several levels of destruction** (start small, go big), and **several things to do at once**, so that one has to choose. The wrecking day is made of these two. The free village stays as it was.

A day lasts ten minutes. It begins with a whole place, a village or an office park as the player chooses, and an empty bank; the player's own bank and golems wait aside. The clock stands still while the menu or the bank is open, and what workers break meanwhile does not count. What was already coming down when the menu was opened does, for three seconds. If so much of a building falls after that that a job there asks for too much of what is left, the job asks for less and pays less; if that would take away more than half of what it asked for, the job is taken off the list and counts neither as done nor as missed.

## Start small, go big

What has been broken, in kilograms, lifts the level. It does not matter who or what broke it.

| Level | From | Tools hit | New |
|---|---|---|---|
| 1 Light hands | 0 | x0.8 | |
| 2 Big hammer | 800 kg | x1.2 | |
| 3 Powder | 2.5 t | x1.35 | Q throws a crate that goes off after 2.2 s, 145 cm around |
| 4 Thunder | 30 t | x1.5 | crates reach 190 cm |
| 5 Mountain | 110 t | x1.7 | crates reach 230 cm; X calls a boulder, 330 cm, every 45 s |

A crate comes back every 13 seconds. One crate sets off another. A crate found before level 3 is a small charge of 80 cm. Each new level offers three gifts, of which one may take one (7, 8, 9): a stronger arm, quicker hands, a worker, a minute more, 300 kg of stuff, swifter powder, wider blasts, or more time for every open job.

## Too much to do

Three jobs are open at once, four from level 3. Each has its own place and clock, and a new one comes soon after one ends.

| Job | What to do | Why one might not |
|---|---|---|
| Break into, or bring down | so many kilograms off one house or wall | takes the longest, pays the most |
| Deliver | break the right stuff, salvage it, H hands it over | the same stuff buys golems and builds |
| A golem is lost | reach it in time and it joins | far away, and only a little time |
| A fuse burns | reach the crate and it is yours; else it blows a hole in the house, a small one before level 3 | the hole may be just what another job needs |
| Build here | some parts by the mark, from the bank. They stay: they cannot be taken back | costs what an order asks for |

A job gives points and 15 seconds, up to three minutes in a day. Jobs that are done within 45 seconds of each other are worth a quarter more each time, up to three times as much. A job that runs out costs nothing: leaving one is a choice, not a mistake. Every tonne broken gives 10 points. Golems and fuses are worth more at higher levels, like the rest.

## Among offices

An office park is the same day with other numbers (`FVillageRush::NumbersOf`), because a block of concrete weighs 400 to 1800 tonnes, many times what a house does, and a park 7000 and more.

| Level | From | To begin with |
|---|---|---|
| 1 Light hands | 0 | glass, furniture, the low brick walls of the yards, the rim of the basin |
| 2 Big hammer | 0.8 t | the panels of brick and thin concrete between the columns, partitions, floors |
| 3 Powder | 2.5 t | a column: cut on the ground, it brings down 20 to 260 t, all that it carried |
| 4 Thunder | 300 t | |
| 5 Mountain | 1500 t | |

The frame is what makes it different. Columns and beams were cast thick with steel in them: a hammer chips them, a pickaxe gets through a column after some forty hard blows on the first level, and powder cuts one at once. So the tools take a block apart panel by panel and the powder brings it down bay by bay. Whoever spends the first minute at one column with a pickaxe has powder at once, and no more than that: the fourth level is beyond what one column carries.

A job to break into a block asks for 250 kg, then 900 kg. With powder it asks for 200, 400 and 650 t, which is two or three columns, then four, then six or so; its mark stands at a column by the door, and its line says "powder at a column". The next charge goes to the next column: a block comes down along its rows. A job pays what the job of its level pays in a village, and ten tonnes broken give four points, not a hundred.

## In the code

`VillageRush.h/.cpp` has all of it. The numbers are in `NumbersOf` (kind of place by kind of place), `ToolPower`, `CrateRadius` and `Offer`. `Structure::blast` takes the cells out, `AVillageActor::Blast` throws the pieces. The best day is kept in the user's game settings.

The tests are deeds of the tour (`VillageDeeds.cpp`), run with `-VillageTour -VillageDeeds -VillageOnlyDeeds -VillageDeed=<name>`:

| Deed | What it does | How long |
|---|---|---|
| `day` | every size of blast, every kind of job, the gifts, the end, both ways of changing the mode | 2 min |
| `play` | a simple player plays a whole day: it takes the job that pays best for its time, looks for a part of it to strike and leaves a place where blows take nothing, throws powder at one column after another, runs to golems and fuses. It neither salvages nor builds, so a person does better. `-VillagePlayTells` logs every part it chooses, `-VillagePlayLevel=3` begins the day on that level | 15 min |
| `boom` | the largest blast three times, and how smooth the frames stay | 1 min |
| `pace` | how soon tools alone reach level 3 | 1 min |

`built_test.cpp` sets powder off at every house of three villages without Unreal.

The numbers were set with `play`. The village's were set with its first player, which struck at one spot and threw every charge at the door: it had powder after about two minutes, level 4 after four and the boulder for the last minute or two, won about one job in three and ended with around 4000 points. The player of today looks for a part to strike and goes from column to column, and does better: in village 1 it has powder after two minutes, level 4 after under four and the boulder after nine, wins 15 jobs of 52 and ends with about 7700 points. The office park's numbers were set against that, with the same player: in office park 1 it has powder after two minutes, level 4 one to two minutes later (two or three columns: none is worth the 300 t alone), the boulder after six and a half, wins 15 jobs of 43 and ends with about 7600 points. Both days lasted 13 minutes with the time that jobs add. Five reviewers then read the code; what they found (a free building job, gifts that filled orders, a fuse that gave powder too early, marks drawn on top of each other and more) is changed.

## Ideas for more

Not made yet, the most promising first:

1. **Two players, one village.** One wrecks, one builds, or both race for the same jobs. By far the most work.
2. **A tower to defend.** Build for two minutes, then boulders fall; what still stands gives points. It uses building and blasts as they are.
3. **Chain reactions as a puzzle.** One crate, one house: bring down as much as possible. Short rounds that are easy to compare.
4. **The same day for everyone.** One village number a day, with the same jobs in the same order, so that points can be compared.
5. **Golems with a stake.** They have houses they like, and grow afraid or fond of the player by what is broken.
6. **Aims for the free village.** A list without a clock: a golem of every stuff, a tower of five metres, a house brought down with one blow.
7. **Tools to find.** The powder lies hidden in cellars and barns, not given by the level.
