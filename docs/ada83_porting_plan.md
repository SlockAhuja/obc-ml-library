# Ada83 Porting Plan & Interface Specification (Draft — Uncompiled)

> [!IMPORTANT]
> **Verification Status Notice:** No Ada83 compiler (`GNAT -gnat83`, ObjectAda, or target cross-Ada) has been run in this repository yet. The package specifications below are design drafts intended to guide the next portability phase after VSSC target compiler selection.

## 1. Architectural Strategy
Maintain the clean two-layer separation already established in the C99 library:
1. Keep the offline Python unified transpiler generating normalized intermediate parameters (`.json` + optional Ada package body `.adb` generator matching `*_model.h`).
2. Implement the runtime engine in Ada83 (`OBCML_Types`, `OBCML_Model_Loader`, per-algorithm inference packages, and freestanding numeric utilities) without `Unchecked_Deallocation` or heap access types (`new`), mirroring the C99 zero-allocation design.

## 2. Proposed Ada83 Core Types & Status Package (`obcml_types.ads`)
```ada
package OBCML_Types is
   type Real is digits 6; -- Target IEEE-754 single-precision mapping (32-bit)
   subtype Feature_Count is Positive range 1 .. 32767;
   subtype Class_Count   is Positive range 1 .. 256;
   subtype Class_Label   is Natural  range 0 .. 255;

   type Real_Array is array (Positive range <>) of Real;

   type Status_Code is (
      OBCML_OK,
      OBCML_ERR_NULL_PTR,
      OBCML_ERR_INVALID_MAGIC,
      OBCML_ERR_UNSUPPORTED_VERSION,
      OBCML_ERR_UNSUPPORTED_ALGO,
      OBCML_ERR_SIZE_MISMATCH,
      OBCML_ERR_CRC_MISMATCH,
      OBCML_ERR_INVALID_MODEL,
      OBCML_ERR_INVALID_INPUT,
      OBCML_ERR_CAPACITY
   );
end OBCML_Types;
```

## 3. Proposed Algorithm Package Specifications

### Decision Tree (`obcml_decision_tree.ads`)
```ada
with OBCML_Types; use OBCML_Types;
package OBCML_Decision_Tree is
   type DT_Node is record
      Threshold     : Real;
      Left_Child    : Integer; -- -1 indicates leaf
      Right_Child   : Integer; -- -1 indicates leaf
      Feature_Index : Integer; -- 1-based Ada index or -1 for leaf
      Class_Label_V : Integer; -- 0..C-1 or -1 for internal
   end record;

   type DT_Node_Array is array (Positive range <>) of DT_Node;

   type DT_Model (Num_Nodes : Positive) is record
      Num_Features : Feature_Count;
      Num_Classes  : Class_Count;
      Max_Depth    : Natural;
      Root_Index   : Positive;
      Nodes        : DT_Node_Array (1 .. Num_Nodes);
   end record;

   procedure Predict (
      Model     : in     DT_Model;
      Features  : in     Real_Array;
      Out_Class :    out Class_Label;
      Status    :    out Status_Code
   );
end OBCML_Decision_Tree;
```

### Linear Regression, Logistic Regression, Linear SVM, Naive Bayes, Neural Network
- Each algorithm maps cleanly to Ada83 unconstrained array types (`Real_Array`) inside discriminated record handles (`Num_Features`, `Num_Classes`, `Num_Rows`, `Num_Layers`) allocated statically at package elaboration time in ROM (`constant` arrays).
- `Neural_Network` mirrors the C99 ping-pong workspace contract via two caller-passed `in out Real_Array` scratch parameters (`Scratch_A`, `Scratch_B`).

## 4. Key Ada83-Specific Porting Considerations
1. **No Unsigned / Bitwise Shift Types in Standard Ada83:** Ada83 lacks Ada95 `Interfaces.Unsigned_32` and modular types (`mod 2**32`). CRC-32 and binary LE unpacking either require compiler-vendor bit-operation packages, lookup-table byte arithmetic using 16-bit/integer splitting, or preferentially **static Ada package body (`.adb`) ROM emission directly from the Python transpiler** to eliminate runtime binary parsing on strict Ada83 targets.
2. **Transcendental Functions:** Ada83 defines no standard math package (`Ada.Numerics.Elementary_Functions` arrived in Ada95). Range-reduced polynomial `Expf`, `Tanhf`, and `Sigmoidf` must be ported directly from [numeric_utils.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/numeric_utils.c) in pure Ada83 floating-point arithmetic.
3. **1-Based Array Indexing Convention:** Transpiler Ada codegen must offset feature and node indices by `+1` or explicitly declare `0`-based subtypes (`array (Natural range <>)`).

## 5. Pending Next Actions for Ada83 Gate
- Confirm compiler (`GNAT -gnat83` or target vendor Ada83).
- Add Python Ada ROM generator backend to `unified_transpiler.py`.
- Cross-check Ada83 runtime vs Python reference parity (`0` prediction discrepancies).

