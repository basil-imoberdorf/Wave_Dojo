# Undo by keeping whole Projects, not a class per kind of edit

The usual way to build undo in a Qt application is `QUndoStack`: one command class per kind of edit, each with hand-written code to do and to reverse it. SPEC §6 originally named it. Our model is made of frozen dataclasses, so every edit already produces a new Project, which shares all unchanged parts with the old one. Undo therefore only has to keep the earlier Projects. We use a small class of our own in the app services: a list of past states, each with the edit's label and the selection, and a position in it.

This removes the most common source of undo bugs, a reversal that doesn't exactly match its edit, and a new kind of edit needs no undo code at all. It also keeps editing free of Qt, as SPEC §4 requires of the app services, so it can be tested without a window. Because Projects compare by value, "is this the saved state?" and "is this what the Checkpoints were computed from?" are plain comparisons.

## Considered Options

- **`QUndoStack` with one command class per edit:** ready-made menu actions and merging of commands, but do and undo code for every edit, and Qt inside the app services.
- **`QUndoStack` with one generic command holding the Project before and after:** no reversal code either, but it still brings Qt into the app services, and what it adds over a list with a position is small.

## Consequences

- Undo covers the Scene and the Simulation settings. The Display settings are part of the Project but not of the history: an undo keeps the current ones.
- The model must stay immutable. A mutable field would let an edit change the past.
- Nodes have no permanent identity in the model. The selection is a path in the Project tree (group and index), so each history entry stores the selection that belongs to it, and an operation that shifts indices returns the new path.
- Memory is no concern: a state costs only the parts that changed. The history is not saved in the Project file.
