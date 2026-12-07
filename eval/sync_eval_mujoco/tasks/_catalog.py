"""Authored object and support geometry used by the SONIC 1.1 task checkers."""
import numpy as np

from ._primitives import (
    AirborneThrow, AnyOf, AtStart, Joint, Lift, NotYet, Pedal, Placement, Pushed,
    Region, Removed, Shape,
)

NEW_TASKS = frozenset(range(9, 72)) - {12, 23, 29, 32, 42, 46, 47, 51, 52, 69}

PICKUPS = {
    9: "green_grasp_cylinder_mount",
    10: "comasset_watering_can_dey3_mount",
    17: "thor_bowl_1_mount",
    25: "shopping_basket007_mount",
    26: "shower_23cm_floor_mount",
    28: "thor_bottle_1_mount",
    30: "handled_storage_box_mount",
}
SHELVES = {
    15: ("can_071_base3_on_third_shelf_mount", 1),
    16: ("can_071_base3_on_second_shelf_mount", 2),
    18: ("green_box_2real_05pct_on_third_shelf_mount", 1),
    19: ("can_071_base3_on_second_shelf_from_top_mount", 2),
    22: ("can_071_base3_on_second_shelf_from_top_mount", 2),
    # This asset has a legacy 'shower' body name but green-box collision meshes.
    57: ("shower_23cm_floor_mount", 1),
}
GREEN_BOX = {
    21: "source_red_cuboid_on_round_table_mount",
    35: "task_obj_0_001_bottle_8_body",
    37: "source_green_cylinder_inside_upper_drawer_mount",
    48: "task_obj_0_001_bottle_13_body",
    55: "source_green_cylinder_on_square_table_mount",
    56: "source_thor_mug_on_square_table_mount",
}


def colliders(prefix, indices):
    return [prefix + "_PrimitiveCollider_" + str(i) for i in indices]


def build_task(task, ctx):
    m, d = ctx.model, ctx.initial

    def region(supports, **kwargs):
        return Region(m, d, supports, **kwargs)

    def place(body, target, **kwargs):
        return Placement(ctx, body, target, **kwargs)

    def green():
        return region("*green_box_floor_collision", walls="*green_box_wall_*_collision")

    def drawer(prefix="drawer_"):
        return region(prefix + "upper_bottom_collision", walls=[
            prefix + "upper_left_wall_collision", prefix + "upper_right_wall_collision",
            prefix + "upper_rear_panel_collision", prefix + "upper_front_inner_wall_collision"],
            ceiling=prefix + "cabinet_top_collision")

    def trash():
        return region("custom_step_trash_can_bin_bottom_collision",
                      walls="custom_step_trash_can_bin_*_wall_collision")

    def cabinet():
        return region("bathroom_sink_cabinet_cabinet_bottom_collision",
                      walls=["bathroom_sink_cabinet_cabinet_" + side + "_collision"
                             for side in ("left", "right", "back")],
                      ceiling="bathroom_sink_cabinet_cabinet_top_collision")

    if task in PICKUPS:
        return [Lift(ctx, PICKUPS[task])], []
    if task in SHELVES:
        body, shelf = SHELVES[task]
        return [place(body, region(f"supplied_shelf_rack_collision_shelf_{shelf}"))], []
    if task in GREEN_BOX:
        result = [place(GREEN_BOX[task], green())]
        # A movable target must remain on the instructed table.
        if task in (35, 37):
            result.append(place("free_green_box_target_container_mount", region("round_table_2real_05pct_top_collision")))
        if task == 48:
            result.append(place("green_box_on_square_table_mount", region("square_table_forward_right_tabletop_collision")))
        return result, []
    if task == 11:
        return [Joint(ctx, "drawer_lower_drawer_slide", .18)], []
    if task == 13:
        prefix = "thor_toilet_toilet_toilet_1_Toilet_1_Mesh"
        target = region(colliders(prefix, [0]), walls=colliders(prefix, range(1, 11)),
                        center_geoms=colliders(prefix, range(11, 25)))
        opened = Joint(ctx, "thor_toilet_toilet_toilet_1_Toilet_1_joint", np.deg2rad(45))
        plunger = place("thor_liftable_plunger_plunger_plunger_3_mount", target)
        return [plunger, opened], [[opened, NotYet(plunger)]]
    if task == 14:
        return [place("thor_mug_1_mount", region(colliders("thor_side_table_215_1_Side_Table_215_1_Mesh", range(14, 24))))], []
    if task == 20:
        opened = Joint(ctx, "thor_book_1_Book_1_book_front_1_joint_0", np.pi / 2)
        base = place("thor_book_1_Book_1_book_1", region(
            "thor_coffee_table_315_1_Coffee_Table_315_1_FP315_Cube_1751_PrimitiveCollider_0"), release=False)
        return [opened, base], []
    if task in (24, 49, 50):
        body = {24: "drawer_top_red_cuboid_mount",
                49: "drawer_top_071_can_base3_mount", 50: "bottle_base2_mount"}[task]
        return [place(body, drawer("side_drawer_seed1_" if task == 50 else "drawer_"))], []
    if task == 31:
        return [place("thor_scrub_brush_1_mount", region("thor_bathroom_cart_1_Cart_1_FP401_Cube_050_PrimitiveCollider_0"))], []
    if task in (34, 54):
        body = "shopping_basket007_mount" if task == 34 else "thor_common_liftable_vase_vase_open_2_mount"
        return [place(body, region("floor", floor=True))], []
    if task == 33:
        target = region("shopping_basket007_basket_body_collision_03", inset=.008)
        mug = place("thor_mug_1_mount", target)
        basket = Lift(ctx, "shopping_basket007_mount", allowed_load=["thor_mug_1_mount"])
        return [mug, basket], [[mug, AtStart(ctx, "shopping_basket007_mount")]]
    if task == 36:
        return [place("comasset_watering_can_dey3_mount", region(
            "thor_manipulathor_liftable_cabinets_cabinet_straight_03_Cabinet_Straight_03_cabinet_straight_03_PrimitiveCollider_1"))], []
    if task == 38:
        box = "free_green_box_target_container_on_drawer_mount"
        bottle = place("task_obj_0_001_bottle_8_body", green())
        return [bottle, place(box, region("round_table_2real_05pct_top_collision"))], [[bottle, AtStart(ctx, box)]]
    if task == 39:
        target = region("destination_garage_garage_roof_collision",
                        walls=["destination_garage_garage_" + side + "_wall_collision" for side in ("left", "right", "back")])
        roof = Shape(m, geoms=target.supports).world(d) - target.origin
        target.top = float(roof[:, 2].min())
        target.height = float(d.geom_xpos[m.geom("floor").id, 2] - target.origin[2])
        target.bottom_lower = target.height
        target.supports = frozenset({m.geom("floor").id})
        return [place("pushable_hand_truck_mount", target, release=False), Pushed(ctx, "pushable_hand_truck_mount")], []
    if task == 40:
        return [place("free_green_box_target_container_on_drawer_seed7_mount", region("round_table_2real_05pct_top_collision"))], []
    if task == 41:
        door = Joint(ctx, "fridge001_lower_door_hinge", np.deg2rad(45))
        pulled = Joint(ctx, "fridge001_lower_drawer_slide", .15)
        return [door, pulled], [[door, NotYet(pulled)]]
    if task in (43, 53):
        target = "round_table_2real_05pct_top_collision" if task == 43 else "square_table_2real_05pct_tabletop_collision"
        return [place("shower_23cm_floor_mount", region(target))], []
    if task == 44:
        return [place("thor_liftable_soap_bottle_soapbottle_soap_bottle_7_mount", cabinet())], []
    if task == 45:
        target = region("task_obj_0_063_tabletrashbin_7_collision_01", inset=.025)
        body = "thor_bedroom_liftable_potato_potato_1_mount"
        flight = AirborneThrow(ctx, body, target)
        return [place(body, target)], [[flight]]
    if task in (58, 62, 63, 64):
        prefix = "custom_step_trash_can_" if task == 58 else "step_trash_can_"
        return [Pedal(ctx, prefix)], []
    if task == 59:
        return [Joint(ctx, "infinigen_door_1013_door_hinge_left_0", np.deg2rad(30))], []
    if task == 60:
        return [place("floor_cardboard_box_mount", region("task_table_top"))], []
    if task == 61:
        bottle = place("task_obj_0_001_bottle_13_body", green())
        block = place("source_red_cuboid_mount", trash())
        return [bottle, block], [[bottle, NotYet(block)], [Pedal(ctx, "custom_step_trash_can_"), NotYet(block)]]
    if task == 65:
        body = "blue_double_height_cylinder_inside_cabinet_mount"
        prefix = "thor_bathroom_sink_bathroomsink_sink_7_Sink_7_sink_7"
        # Collider 5 is an authored basin insert; the cylinder may rest on it.
        sink = AnyOf(*(place(body, region(colliders(prefix, [i]), walls=colliders(prefix, range(1, 5))))
                       for i in (0, 5)))
        closed = Joint(ctx, "bathroom_sink_cabinet_side_door_hinge", np.deg2rad(5), closed=True)
        return [sink, closed], [[Removed(ctx, body, cabinet()), NotYet(closed)], [closed, NotYet(sink)]]
    if task == 66:
        handle = Joint(ctx, "room_door_blender_handle_rotate_joint", .20, hand=True)
        door = Joint(ctx, "room_door_blender_door_hinge_joint", np.deg2rad(30))
        return [door], [[handle, NotYet(door)]]
    if task == 67:
        prefix = "thor_garbage_can_bin_24_bin_24_Cylinder"
        return [place("thor_candle_1_mount", region(colliders(prefix, [0]), walls=colliders(prefix, range(1, 9))))], []
    if task == 68:
        prefix = "thor_robothor_support_sidetable_robothor_side_table_strind_RoboTHOR_side_table_strind_mesh"
        return [place("thor_robothor_liftable_kettle_kettle_1_mount", region(colliders(prefix, range(11, 15))))], []
    if task == 70:
        prefix = "thor_fridge_23_Fridge_23_FridgeBodyMesh_bdc6b58a"
        body = "thor_wine_bottle_1_mount"
        bottle = AnyOf(*(place(body, region(colliders(prefix, [i]),
                                           walls=colliders(prefix, [4, 5, 13]), ceiling=colliders(prefix, [7])))
                         for i in (8, 9, 10, 11, 14, 18, 22, 26)))
        doors = ["thor_fridge_23_Fridge_23_Mesh_f0a65560__1", "thor_fridge_23_Fridge_23_Mesh_6a1cc4d7__1"]
        closed = [Joint(ctx, j, np.deg2rad(5), closed=True) for j in doors]
        opened = AnyOf(*(Joint(ctx, j, np.deg2rad(30)) for j in doors))
        return [bottle, *closed], [[opened, NotYet(bottle)], [bottle, opened]]
    if task == 71:
        bowl = "thor_bowl18_Bowl_18_bowl_18"
        candle = place("thor_candle1_mount", region(colliders(bowl, range(4)),
                       walls=colliders(bowl, range(4, 20, 2))))
        # DrawerMesh_0 is upper left when facing the dresser (+world y).
        prefix = "thor_dresser_205_pull_out_Dresser_205_1_DrawerMesh_0"
        mug = place("thor_mug1_mount", region(colliders(prefix, [0]), walls=colliders(prefix, range(1, 5)),
                    ceiling="thor_dresser_205_pull_out_Dresser_205_1_DresserMesh_PrimitiveCollider_0"))
        closed = Joint(ctx, "thor_dresser_205_pull_out_Dresser_205_1_joint", .01, closed=True)
        return [candle, mug, closed], [[candle, NotYet(mug)], [mug, NotYet(closed)]]
    raise ValueError(f"No built-in goal definition for task{task}")
