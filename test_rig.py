"""Auto Rig finds the joints of models, binds them, builds controls, moves a take onto them and makes the model ready for capture.
Run: blender -b --factory-startup --python-exit-code 1 --python test_rig.py [-- people sizes shapes dog]     (all parts without a name)
The clothed sample man of Face Live is the model with known joints: his own rig and weights are thrown away first."""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import face_live  # noqa: E402
from face_live.autorig import build  # noqa: E402

face_live.register()
C = bpy.context
PARTS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["people", "sizes", "shapes", "dog"]
p = C.scene.autorig


def clear():
    p.skeleton = None
    p.meshes.clear()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)


def pick(*objects):
    build.select(C, objects[0], objects)


def fails(operator, words):
    try:
        operator()
    except RuntimeError as error:
        assert words in str(error), error
    else:
        raise AssertionError(f"Should have failed with: {words}")


def add(name, co, tri):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(co, float).tolist(), [], np.asarray(tri).tolist())
    obj = bpy.data.objects.new(name, mesh)
    C.scene.collection.objects.link(obj)
    C.view_layer.update()
    pick(obj)
    return obj


def man():
    """(meshes without any rig, {joint: where it really is})"""
    clear()
    with bpy.data.libraries.load(str(HERE / "face_live" / "sample_man.blend")) as (there, here):
        here.objects = there.objects
    for obj in here.objects:
        C.scene.collection.objects.link(obj)
    armature = next(o for o in here.objects if o.type == "ARMATURE")
    meshes = [o for o in here.objects if o.type == "MESH"]
    armature.data.pose_position = "REST"
    C.view_layer.update()
    joints = {b.name: armature.matrix_world @ b.head_local for b in armature.data.bones}
    for obj in meshes:
        world = obj.matrix_world.copy()
        for modifier in [m for m in obj.modifiers if m.type == "ARMATURE"]:
            obj.modifiers.remove(modifier)
        obj.vertex_groups.clear()
        obj.parent, obj.matrix_world = None, world
    bpy.data.objects.remove(armature)
    C.view_layer.update()
    pick(*meshes)
    return meshes, joints


def off(skeleton, joints):
    """How far each joint is from the real one, in percent of the height."""
    tall = max(skeleton.dimensions)
    return {b.name: 100 * (skeleton.matrix_world @ b.head_local - joints[b.name]).length / tall for b in skeleton.data.bones if b.name in joints}


def weights(meshes):
    for obj in meshes:
        for vertex in obj.data.vertices:
            used = [g.weight for g in vertex.groups if g.weight > 0]
            assert len(used) <= 4 and abs(sum(used) - 1) < .01, (obj.name, vertex.index, used)


def spots(skeleton, frames):
    out = []
    for frame in frames:
        C.scene.frame_set(frame)
        out.append({b.name: (skeleton.matrix_world @ b.matrix).translation for b in skeleton.pose.bones})
    return out


def take(skeleton):
    """A made-up motion of all bones, frames 1 to 20."""
    random = np.random.RandomState(2)
    for bone in skeleton.pose.bones:
        if bone.name == "root":
            continue
        far = .25 if bone.name.startswith(("spine", "neck", "head", "clavicle", "pelvis", "tail")) else .5
        for frame in (1, 8, 20):
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = Quaternion(Vector(random.randn(3)).normalized(), random.uniform(-far, far))
            bone.keyframe_insert("rotation_quaternion", frame=frame)


def still(skeleton):
    """The skeleton does not move when it starts to follow the controls."""
    C.view_layer.update()
    return max((skeleton.pose.bones[b.name].matrix.translation - b.head_local).length for b in skeleton.data.bones) / max(skeleton.dimensions) < 1e-4


if "people" in PARTS:
    fails(bpy.ops.autorig.auto, "Select the meshes")
    meshes, joints = man()
    # from the side: it says so, turns the model and finds the joints
    turn = Matrix.Rotation(math.radians(90), 4, "Z")
    for obj in meshes:
        obj.matrix_world = turn @ obj.matrix_world
    C.view_layer.update()
    fails(bpy.ops.autorig.auto, "Turn to Front")
    assert p.turn == 270 and p.kind == "HUMAN", (p.turn, p.kind)
    bpy.ops.autorig.turn()
    assert p.turn == 0

    meshes, joints = man()
    bpy.ops.autorig.auto()
    skeleton, rig = p.skeleton, build.controls_of(p.skeleton)
    wrong = off(skeleton, joints)
    print("Joints: mean %.2f, worst %.2f %% of the height (%s)" % (np.mean(list(wrong.values())), max(wrong.values()), max(wrong, key=wrong.get)))
    assert {n.lower() for n in joints} == {b.name for b in skeleton.data.bones}
    assert max(wrong.values()) < 3 and np.mean(list(wrong.values())) < 1.2
    weights(meshes)
    assert still(skeleton) and all(build.armature_modifier(o).object == skeleton for o in meshes)
    hair = next(o for o in meshes if "Hair" in o.name)
    assert [g.name for g in hair.vertex_groups if any(e.group == g.index and e.weight > 0 for v in hair.data.vertices for e in v.groups)] == ["head"]
    body = next(o for o in meshes if o.name == "Sample Man")
    used = {body.vertex_groups[g.group].name for v in body.data.vertices for g in v.groups}
    assert {"head", "neck_01", "hand_l", "index_03_r"} <= used, sorted(used)
    fails(bpy.ops.autorig.auto, "already has a rig")

    # the controls move the model
    hand = rig.pose.bones["hand_ik.L"]
    before = (skeleton.matrix_world @ skeleton.pose.bones["hand_l"].matrix).translation
    hand.matrix = Matrix.Translation((-.1, -.2, .3)) @ hand.matrix
    C.view_layer.update()
    moved = (skeleton.matrix_world @ skeleton.pose.bones["hand_l"].matrix).translation - before
    assert (moved - Vector((-.1, -.2, .3))).length < .01, moved

    # moving a joint, then weights and controls again: same rig object
    bpy.ops.autorig.joints()
    skeleton.data.edit_bones["lowerarm_l"].head.y += .01
    bpy.ops.autorig.joints()
    pick(*meshes)
    bpy.ops.autorig.weights()
    bpy.ops.autorig.controls()
    assert build.controls_of(skeleton) == rig and still(skeleton) and len([b for b in rig.data.bones if b.name.startswith("AnimationNoPro")]) == 53
    weights(meshes)

    # to Face Live, a take, and the take onto the controls
    pick(*meshes)
    bpy.ops.autorig.use()
    f = C.scene.face_live
    assert f.face.name == "Sample Man" and f.head == skeleton and f.head_bone == "head" and f.body and not build.follows_controls(skeleton)
    found = face_live.body.find(skeleton, "head")
    assert len(found) == 46 and found["hips"] == ["pelvis"] and len(found["chest"]) == 3, (len(found), found)
    face_live.body.apply(skeleton, "head", {"upper_arm.L": Quaternion((0, 1, 0), -1.4), "head": Quaternion()})
    C.view_layer.update()
    arm = skeleton.pose.bones["upperarm_l"]
    assert (arm.tail - arm.head).normalized().z > .9, "The arm did not go up"
    fails(bpy.ops.autorig.bake, "no captured motion")
    take(skeleton)
    action, frames = skeleton.animation_data.action, (1, 5, 13, 20)
    real = spots(skeleton, frames)
    bpy.ops.autorig.bake()
    assert build.follows_controls(skeleton) and skeleton.animation_data.action == action
    assert {o for o in bpy.data.objects if o.type == "ARMATURE"} == {skeleton, rig}, "The helper is still there"
    copied = spots(skeleton, frames)
    error = max((a[n] - b[n]).length for a, b in zip(real, copied) for n in a)
    print("Mocap to controls: worst joint %.5f m" % error)
    assert error < .001
    bpy.ops.autorig.controls()  # building again keeps the motion
    assert rig.animation_data.action
    error = max((a[n] - b[n]).length for a, b in zip(real, spots(skeleton, frames)) for n in a)
    assert error < .001, error
    bpy.ops.autorig.follow()
    assert not build.follows_controls(skeleton) and rig.hide_get()

if "sizes" in PARTS:
    # sizes from an ant to a tower
    for factor in (.01, 100):
        meshes, joints = man()
        for obj in meshes:
            obj.matrix_world = Matrix.Scale(factor, 4) @ obj.matrix_world
        C.view_layer.update()
        pick(*meshes)
        bpy.ops.autorig.auto()
        wrong = off(p.skeleton, {n: v * factor for n, v in joints.items()})
        assert p.kind == "HUMAN" and max(wrong.values()) < 3.5 and still(p.skeleton), (factor, max(wrong.values()))
        weights(meshes)

if "shapes" in PARTS:
    # loose pieces with nothing between them: a head, hands and shoes
    meshes, joints = man()
    pick(*[o for o in meshes if "Clothes" not in o.name])
    bpy.ops.autorig.detect()
    assert p.kind == "PROP" and "Joints not found" not in p.note, p.note

    # head and shoulders, cut open below and at the arms
    meshes, joints = man()
    co, tri = build.arrays(C, [o for o in meshes if o.name in ("Sample Man", "Sample Man Clothes")])
    keep = (co[:, 2] > joints["spine_03"].z) & (abs(co[:, 0]) < .2)
    used, tri = np.unique(tri[keep[tri].all(1)], return_inverse=True)
    clear()
    bust = add("Bust", co[used], tri.reshape(-1, 3))
    f = C.scene.face_live
    f.eye_left = other = add("Other", co[used], tri.reshape(-1, 3))
    face_live.State.take = []
    fails(bpy.ops.autorig.use, "Finish the recording")
    face_live.State.take = None
    assert "error" in face_live.remote.call("rig", {"action": "use", "objects": ["Nothing"]})
    answer = face_live.remote.call("rig", {"action": "use", "objects": ["Bust"]})["result"]  # rigs it first
    assert answer["skeleton"] == p.skeleton.name and "Bust" in answer["found"] and f.eye_left is None and other.parent is None
    for action, on in (("controls", True), ("controls", True), ("mocap", False)):
        assert "result" in face_live.remote.call("rig", {"action": action}) and build.follows_controls(p.skeleton) == on
    build.follow_controls(p.skeleton, True)
    face_live.autorig.free(f.head)
    assert not build.follows_controls(p.skeleton)
    assert f.face == bust and f.head == p.skeleton and f.head_bone == "head" and build.controls_of(p.skeleton)
    assert p.kind == "BUST" and [b.name for b in p.skeleton.data.bones] == ["root", "spine_03", "neck_01", "head"] and still(p.skeleton)
    assert max(v for n, v in off(p.skeleton, joints).items() if n in ("neck_01", "head")) < 8
    weights([bust])

    # a box
    clear()
    corners = [(x, y, z) for x in (-.3, .3) for y in (-.2, .2) for z in (0, 1)]
    box = add("Box", corners, [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)] * 2)
    bpy.ops.autorig.detect()
    assert p.kind == "PROP"
    # joints that are not there get usual places
    p.kind = "HUMAN"
    bpy.ops.autorig.skeleton()
    assert "not found" in p.note and len(p.skeleton.data.bones) == 53 and abs(max(b.tail_local.z for b in p.skeleton.data.bones) - 1) < .02
    first = p.skeleton.name
    p.kind = "PROP"
    bpy.ops.autorig.skeleton()
    assert len([o for o in bpy.data.objects if o.type == "ARMATURE"]) == 1, "A skeleton that was never used should go"
    bpy.ops.autorig.weights()
    bpy.ops.autorig.controls()
    assert still(p.skeleton)
    weights([box])

if "dog" in PARTS:
    # a dog of tubes that looks to +Y
    clear()
    limbs = [((0, .5, .7), (0, -.5, .75), .16), ((0, -.5, .75), (0, -.75, 1.05), .09), ((0, -.7, 1.05), (0, -.98, 1), .09), ((0, .55, .75), (0, 1, .95), .03)]
    limbs += [((x, y, .7), (x, y + .02, .03), .055) for x in (-.13, .13) for y in (-.42, .45)] + [((x, y + .02, .03), (x, y - .1, .03), .04) for x in (-.13, .13) for y in (-.42, .45)]
    balls = [(Vector(a).lerp(Vector(b), t), r) for a, b, r in limbs for t in np.linspace(0, 1, 9)]
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
    ball = C.object
    ball.data.calc_loop_triangles()
    round_co, round_tri = np.array([v.co for v in ball.data.vertices]), np.array([t.vertices for t in ball.data.loop_triangles])
    bpy.data.objects.remove(ball)
    co = np.concatenate([round_co * r + np.array(c) for c, r in balls]) * (-1, -1, 1)
    dog = add("Dog", co, np.concatenate([round_tri + i * len(round_co) for i in range(len(balls))]))
    bpy.ops.autorig.detect()
    assert p.kind == "ANIMAL" and p.turn == 180, (p.kind, p.turn)
    bpy.ops.autorig.turn()
    bpy.ops.autorig.auto()
    bones = p.skeleton.data.bones
    assert len(bones) == 31 and still(p.skeleton) and bones["head"].tail_local.y < bones["pelvis"].head_local.y < bones["tail_04"].tail_local.y
    weights([dog])
    bpy.ops.autorig.follow()
    take(p.skeleton)
    legs = ("hand_l", "paw_r", "foot_l", "ball_r", "head")
    real = spots(p.skeleton, (1, 13))
    bpy.ops.autorig.bake()
    error = max((a[n] - b[n]).length for a, b in zip(real, spots(p.skeleton, (1, 13))) for n in legs)
    assert error < .01, error

print("OK", *PARTS)
