# Wave Dojo: Help

## Controls

| To | do this |
|---|---|
| Add something | drag it from the Builder onto a view, or double-click it |
| Select | click it in a view or in the Project tree |
| Move | drag the selected item, or use the arrow keys |
| Rotate | drag the bent arrow beside the selected item. It stops by itself at 0°, 90°, 180° and −90° |
| Change a size | drag one of the small white squares on the selected item |
| Bend a Lens or mirror surface | drag the small white circle on it to the left or right. In between it becomes flat |
| Resize the Scene | drag one of its Edges or corners. Everything in it stays where it is, unless *Scale positions* is on (select *Scene* in the Project tree) |
| Move straight, or rotate in steps of 15° | hold Shift while dragging |
| Drag without rounding and snapping | hold Alt while dragging |
| Cancel a drag, or deselect | Esc |
| Enter exact values | type them in the Properties panel, then press Enter. Other units work too, such as `550 nm`, `20 fs` or `25 %` |
| Rename, duplicate, delete | F2, Ctrl+D, Delete |
| Change the order | drag the entry in the Project tree, or press Ctrl+Up or Ctrl+Down. Where two items overlap, the lower one in the tree wins |
| See what something does | switch it off and on again: click the eye beside it in the Project tree, or select it and press H |
| Turn a Lens or mirror front to back | *Edit → Reverse* |
| Undo, redo | Ctrl+Z, Ctrl+Y |
| Zoom | mouse wheel |
| Pan | drag anywhere except on the selected item and the Edges of the Scene, or drag with the middle button |
| See the whole Scene | Home |
| Play, pause | Space |
| Jump to a moment | click on the time slider or drag it |
| Fullscreen | F11 |
| This help | F1 |

On an item that looks small, some or all of the white handles are missing, so that they don't get in the way. Zoom in to see them.

Every panel and either view can be closed. The View menu brings them back, and so does a button in the header of the view that is left.

**Weak waves** become visible with the *Gain* slider above a view, or with *Auto*, which always fits the colours to what is shown.

**Line Sources and Gaussian Beams are one-sided at first:** they send their wave only in the direction of the arrow. Switch *One-sided* off in the Properties panel, and they send it both ways.

**An amber triangle** marks a place where two items overlap. Point at it to see which ones.

**Conic constant:** the shape of a Lens or mirror surface away from its middle. 0 is a circle, −1 a parabola. The *Aspheric Lens* and the *Parabolic Mirror* in the Builder show what it is good for: they bring parallel light together in one point.

## White light and colours

At first, all light in a Scene has one wavelength, the Design Wavelength. A Source can also have its own, or emit several at once. Glass bends each wavelength as it does in reality, so a prism splits them, and so does a Diffraction grating.

| To | do this |
|---|---|
| Make white light | select a Source and choose *Spectrum* as its *Light*. It then emits red, green and blue (630, 532 and 467 nm), which look white together |
| Change these wavelengths, or their colours | select *Scene* in the Project tree. The Spectrum belongs to the Scene, so it is the same for all Sources that emit it. The eye switches a wavelength off |
| Give one Source another wavelength | type its *Wavelength*. Sources of the same wavelength interfere, those of different ones don't |
| Make a prism split light more | give its glass a small *Abbe number*. That needs the Material *Custom n*. Real glasses have 20 to 95 |
| See where each colour goes | put a Probe across the light, and press *By wavelength* in the Scope |

**What the views show.** With more than one wavelength, both views change to the colormap *Colours of light*. The Intensity view shows how bright each colour is, and the Field view its crests. Troughs are black there. All other colormaps show the sum of the waves. Each view remembers what you choose for one wavelength and for several.

**What the colours mean, and what they don't:**

- **Three wavelengths make no rainbow.** Behind a prism, sunlight makes a band with every colour in it. Here, there are three beams with nothing in between. Yellow or turquoise only appears where two of them overlap.
- **A colour says which wavelength it is,** not how bright the eye would see it. Each gets the strongest colour that the screen has for it, although the eye sees green light much better than red or blue. Infrared is shown in red and ultraviolet in violet. If you pick another colour, the waves stay the same.
- **Weak light looks brighter than with the other colormaps.** 1% of the light still has 10% of the brightness, as on every photo. So reflections show that you wouldn't see otherwise.

**Every wavelength takes as much time and memory as the first.** With a Spectrum, the grid also gets finer: at least 12 cells for the shortest wavelength. So a Precompute with red, green and blue takes about 8 times as long as one with the Design Wavelength of 550 nm alone.

## Focal points

Two pink marks show where a Lens or curved mirror focuses. The **crosshair** is the textbook focal point. The **dot** is where the light is expected to be brightest, if a plane wave fills the whole aperture. It usually lies a little closer, because of diffraction and because the outer rays are bent more. A shorter or tilted Line Source, or a Point Source, focuses somewhere else. A pale, broken crosshair marks a virtual focal point, from which the light only seems to come. It has no dot, because no light meets there. The exact distances are in the Properties panel.

**With several wavelengths**, small crosshairs in the colours of the light show where each of them focuses, because glass bends blue light more than red. The *Chromatic shift* in the Properties panel is the distance between the outermost two. Nothing snaps to the small crosshairs. They need a glass whose n depends on the wavelength, which a Custom n without an Abbe number doesn't.

**A flat mirror in the way** turns the light, and the marks go with it. They stand where the light really meets, and their name says "reflected". Every straight side of a reflective rectangle or polygon counts, but only from outside. Select the flat mirror to see the focal points that it reflects from an Optical Axis. They follow while you drag or turn it.

## Optical Axes

An Optical Axis is a line on which Lenses, mirrors and shapes stay lined up.

| To | do this |
|---|---|
| Put something on the axis | drag it close to the line. Its outline jumps onto it before you let go |
| Move it along the axis | drag it, or use the arrow keys. The others stay where they are, and it stops where it touches the next one |
| Take all that are behind it along | hold Shift while dragging |
| Set an exact distance | type the *Gap* in the Properties panel. What is behind moves along |
| Take it off the axis | drag it well away from the line, or *Edit → Detach from axis* |
| Move the whole axis | select the axis, then drag its line or anything on it |
| Cement two Lenses | push them together until they touch. If the sign is a red "≠", let go and press *Cement* beside the radius: it copies the surface of the neighbour |

**The sign on the common edge** says how two neighbours meet: "=" they are cemented, "≠" they touch, but their surfaces don't match. While you drag, a green "=" means that letting go docks them, a red "≠" or "×" that they don't match or collide. Without a sign there is a Gap, even if it is too small to see. Alt lets you leave such a small Gap.

**Select the axis** to see all focal points on it. The pink ones belong to all Lenses together. The others have the colour of their Lens, and its name beside them. Cemented Lenses count as one. If parallel light leaves as parallel light, as in a telescope, the Properties panel says *afocal* and gives the magnification. Then the pink marks are missing, because the light meets nowhere. With a single Lens selected, only its own marks show, or those of the whole group if it is cemented.

## Diffraction gratings

A Diffraction grating is a row of bars with slits between them. It splits a beam into several, the *orders*. While it is selected, thin rays in the colours of the light show where they go, and the Properties panel lists the angles for every wavelength. The longer the wave, the larger the angle. Only the order that goes straight on is the same for all. Both are for light that arrives along the grating's own axis, so they are off if you tilt the grating alone. Tilt the Source with it, or keep in mind that everything turns.

- **The spacing decides where the light goes:** the closer the slits, the larger the angles. If the spacing is smaller than the wavelength, the light only goes straight on and back.
- **Slit width and thickness decide how bright each order is.** Mirrors send half of the light back. Glass lets nearly all of it through. Bars that delay it by half a wavelength (0.55 µm thick for n = 1.5 and green light) leave little to go straight on, so most of it goes into the orders beside.
- **The more slits the beam covers,** the sharper the orders.

## Snapping

What you drag jumps to places nearby. A green line or ring shows it, and the status bar says what was found:

- the middle of the Scene's height, and the line of an Optical Axis,
- focal points: a Point Source or a Probe jumps to a focal point of a Lens or mirror (crosshair or dot), and a Lens to where its focal point meets a Point Source or that of another Lens. On an Optical Axis, the Lenses in front count as one. That is how a telescope is focused: drag the first Lens of the eyepiece with Shift,
- the place where two Optical Axes cross: a Lens or curved mirror on one of them jumps there with its focal point (crosshair), and a Source or Probe with its middle. This helps if a flat mirror stands on the crossing. It goes there with Alt held down, because without Alt it attaches to an axis and turns to its direction,
- focal points that a flat mirror reflects, also from one Optical Axis to another. That is how a Newtonian telescope is focused: put the flat mirror in front of the focus of the main mirror, drag the axis of the eyepiece sideways until it goes through the reflected focal point, and then the eyepiece along it,
- the x and the y of other items.

If two of them are too close together to choose, zoom in. Alt switches all of it off.

## Probes and the Scope

A Probe is a line along which the wave is plotted, in a small window of its own: the Scope. The curves follow while you drag the Probe, also while the waves play. Close the Scope with its ×, and click a Probe to bring it back. Its scale grows with the waves and never shrinks by itself. A double-click on a plot resets it.

The numbers below the plots are for orientation only. **The width is meant for a single peak**, such as a focus. If there are several peaks on the Probe, it is that of the highest one, and along a beam with ripples that of a single ripple.

**By wavelength** in the title bar of the Scope splits the curve of the selected Probe into one for every wavelength, in the colours of the light and with numbers for each. Behind a grating or a prism, this shows where each colour goes. The button is grey while there is only one wavelength.

## Grid cells and raw values

*Grid cells*, in the View menu and above each view, shows the cells that the waves are computed on, once you have zoomed in far enough. Glass is grey, and paler where a cell is only partly glass. Mirrors are chequered and absorbers violet. Their rims are staircases, because each cell belongs to them as a whole or not at all.

*Raw values*, beside it, gives each cell the one colour of its value. Otherwise the picture is smoothed between the cells. **Use it zoomed in:** zoomed out, most cells are skipped, and patterns appear that aren't in the waves.

## What the picture can't show

The picture shows the right physics, but numbers read off it are only roughly right.

- **Everything is tiny.** A Scene is a few hundred wavelengths wide, so each setup is about a thousand times smaller than the real instrument. Light spreads by diffraction far more than it does there.
- **Lens errors hardly show.** They shrink with the setup, but the wavelength doesn't. At F/7 a single Lens focuses as well as the corrected objective of a telescope. Only wide apertures and steep angles show what a correction is for.
- **Two dimensions.** Every shape is the cross-section of an endless cylinder, so a round Lens acts like a cylindrical one. The waves of a Point Source fade more slowly than in space and leave a trail behind them. There is no astigmatism either.
- **One polarization.** The electric field points out of the screen.
- **A Pulse doesn't spread in glass.** All of its light has the refractive index of one wavelength, that of its Source, although a real Pulse holds many.
- **Different wavelengths don't flicker in the Intensity view.** Where they meet, their intensities add up, as for the eye. The Field view shows how the waves grow and fade together.
- **Glass has no anti-reflection coating.** Every surface reflects 4 to 6% of the light. In setups of several Lenses that gives ghost images and fringes.
- **Absorbing Edges reflect light that grazes them:** 5% of the amplitude at 70° from the perpendicular, and 33% at 80°. At a high Gain it is visible.
- **A Wave Packet changes its shape** on its way, also in empty space. It is so short that it holds many wavelengths, and on the grid they travel at slightly different speeds.
- **A focus can be brighter than the colours can show.** At Gain 1 the colours end at the amplitude of the brightest Source, but a Lens can make the wave several times as high. Everything above looks the same, and so does the surrounding of a Point Source. Lower the Gain, or use *Auto*. In *Colours of light*, light that is too bright turns white or yellow, whatever its true colour.
- **A focused Gaussian Beam is brightest before its focus distance.** The narrower the beam is at the Source, the larger the difference. The Properties panel shows the *Expected peak*.

## Examples

*File → Examples* opens a copy, so you can change everything. Save asks for a new name.

### Plano-convex Lens

A plane wave meets a Lens with its curved side first. The focus is drawn out along the axis, because the outer rays cross the axis earlier than the inner ones. Reverse the Lens to see that it gets worse.

### Plano-convex Lens, finer grid

The same on a grid with cells half as large. It needs four times the memory and about eight times as long.

### Double slit

A plane wave passes two slits in a mirror. Behind them the waves overlap and make fringes. The Probe shows them as a curve.

### Prism

A Gaussian Beam crosses a prism of glass and leaves it 39° away from its old direction. It has a single wavelength. The last example shows how a prism splits white light.

### Concave mirror

A short pulse is focused by a mirror and spreads out again afterwards.

### Cooke triplet

Three Lenses that make a sharp and flat image, and in the same place, switched off, a single Lens of the same focal length. Switch *Cooke triplet* off and *Single Lens instead* on to compare them. The Probe stands where the image should be, for instance on the film of a camera.

- **What to see:** two beams arrive, one straight and one at 20°. The triplet brings both to a focus on the Probe.
- **The triplet's gain is a flat image, not sharper foci.** The single Lens has a sharp focus at 20° too, even a brighter one. But it is 23 µm in front of the Probe, because the image of a single Lens is curved. On the Probe, the triplet's focus is about half as wide.
- **On the axis both are equally sharp**, and the single Lens is brighter, because the six surfaces of the triplet reflect a third of the light.
- **To read the width of the tilted beam's focus** in the Scope, push the Probe up by 10 µm, so that the straight beam isn't on it any more.

### Telescope

Seven Lenses: an objective of three that are cemented together, and an eyepiece of four. The light of a star arrives at 2° upwards, and leaves the eyepiece at about 8.6° downwards. So the telescope magnifies angles 4.3 times and turns the image upside down.

- **Switch the star at 2° off and the one on the axis on** to compare. Both at once would make fringes.
- **The beam behind the eyepiece spreads by 3 to 4°.** That is diffraction, because it is only a few wavelengths wide.
- **Select the axis:** the Properties panel says *afocal* and gives the magnification.
- **The Field view is closed**, because with the whole telescope in view a wavelength has only about two pixels, which makes false patterns. Zoom in before you open it.

### Newtonian telescope

A parabolic main mirror collects the light, a flat mirror turns it out of the tube before it meets, and one Lens is the eyepiece. The focal point of the main mirror, reflected by the flat one, lies on that of the eyepiece. So parallel light leaves as parallel light, and angles grow 3 times (150 µm / 50 µm).

- **A star is drawn as two beams,** one above the flat mirror and one below. A real star lights up the whole tube, but the middle of it is in the shadow of the flat mirror.
- **Switch the two beams on the axis off and the two at 2° on.** The light leaves the eyepiece about 6° beside its axis. All four at once would make fringes.
- **The stripes in the focus are real:** the two beams cross there and interfere.
- **Focus it yourself:** drag the eyepiece away along its axis, and the beams behind it no longer run side by side. Drag it back until the green ring shows that both focal points meet.
- **Select the flat mirror** and turn it or move it to see where the focal point goes. Hold Alt while you move it, because without Alt it attaches to an axis.
- **The Field view is closed** for the same reason as in the telescope above.

### White light: grating and prism (exaggerated)

Two white beams of red, green and blue light. The left one meets a prism, the right one a Diffraction grating, and a wall between them absorbs what would get from one half to the other. Both split the light, **but in opposite order: the prism bends blue the most, the grating red.**

- **Why opposite?** A grating bends light according to its wavelength, and red has the longest. A prism bends it according to the refractive index of its glass, and that is highest for blue.
- **The glass of the prism doesn't exist.** Its Abbe number is 10, while real glasses have 20 to 95. A prism of real glass also splits white light, but the colours would need a longer way to separate than there is in this Scene. The grating isn't exaggerated.
- **To measure it,** click a Probe and press *By wavelength* in the Scope. Each colour has a peak of its own.
- **Select the grating** to see where its orders should go. Red leaves at 52°, green at 42° and blue at 36°. What goes straight on stays almost white, because that direction is the same for all colours.
- **The other beams at the prism are real, too.** Its front reflects a part of the light upwards, and some of it leaves through the base.
- **Try it:** switch a colour of the Spectrum off. Or choose N-SF11 as the Material of the prism, a real glass with strong dispersion (Abbe number 26): the three beams then run into each other.
- **It is the largest example.** It takes about 7 s to compute. A jump on the time slider may take half a second, because three wavelengths need three times the memory. It takes longer if other programs use much of the GPU's memory.
