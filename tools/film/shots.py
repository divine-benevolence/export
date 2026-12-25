"""Blender shots for the film of Export. Run: see bl.py."""
from bl import *
def lift():
    new(bg="#071A15", strength=.55); wall, fl, br, dk = mat("#17503F", .6), mat("#0E3B2E", .5), mat("#E0B244", .25, 1.), mat("#0A2A21", .5); cols = ("#EFE6CF", "#D9C48A", "#9FD1B7", "#6FB59A", "#5AA0C9", "#C98B5A"); C = []
    for f in range(6):
        z = f * 1.7; box((0, 1.2, z - .06), (9, 3.4, .12), fl, bevel=.01); box((-2.9, 2.4, z + .8), (3., .1, 1.5), wall, bevel=0); box((2.9, 2.4, z + .8), (3., .1, 1.5), wall, bevel=0); area((-2.8, 1., z + 1.5), (-2.8, 1.6, z), .8, 34, "#FFDFA0"); area((2.8, 1., z + 1.5), (2.8, 1.6, z), .8, 34, "#FFDFA0"); R = random.Random(f + 3); n = 2 + (5 - f) * 2; s = .85 - (5 - f) * .115
        for i in range(n): u = (i + .5) / n; x = (-4.1 + u * 2.6) if i % 2 == 0 else (1.5 + u * 2.6); box((x, 1.3 + R.uniform(-.3, .3), z + s * .5), (s * .8, s * .8, s), mat(cols[5 - f], .4), (0, 0, R.uniform(-.4, .4)), .03)
    for x in (-.85, .85): box((x, .9, 4.6), (.1, .1, 11.), br, bevel=.01); box((x, 1.9, 4.6), (.08, .08, 11.), br, bevel=.01)
    g = bpy.data.objects.new("cab", None); bpy.context.collection.objects.link(g); K = [box((0, 1.4, .05), (1.5, 1.2, .08), br, bevel=.02), box((0, 1.4, 1.42), (1.5, 1.2, .08), br, bevel=.02), box((0, 1.98, .72), (1.45, .05, 1.3), dk, bevel=0), box((0, 1.4, .42), (.62, .62, .62), mat("#F4E9C8", .35, coat=.6), bevel=.05)] + [cyl((x, .84, .72), .018, 1.3, br, v=12) for x in (-.6, -.3, .3, .6)] + [cyl((0, 1.4, 6.4), .015, 10., mat("#222222", .4, 1.), v=8)]
    for o in K: o.parent = g
    lp = area((0, 1.2, 1.3), (0, 1.4, 0), .7, 40, "#FFE7B0"); lp.parent = g; area((-5, -7, 8), (0, 1, 4), 4, 420, "#CFF5E4"); c = Cam(40, 4)
    def up(t): z = 8.55 - 6.9 * (ease(t * 1.0)); g.location = (0, 0, z); c.at((2.6 - 1.2 * t, -7.6, z + 1.9 - .8 * t), (0, 1.2, z + .7), (0, .9, z + .7))
    return up
def fuse():
    new(bg="#0B1F19", strength=.6); box((0, 0, -.05), (30, 30, .1), mat("#174B3B", .4), bevel=0); R = random.Random(4); a_ = [mat(k, .3, coat=.6) for k in ("#E9C15A", "#D9A93A", "#F3D68A")]; b_ = mat("#6FC3E0", .3, coat=.6); g_ = mat("#7FE0A8", .28, coat=.8, emit=.15); A = []; n = 5
    for x in range(n):
        for y in range(n): h = R.uniform(.35, 1.5); s = R.uniform(.55, 1.6); A.append((box((0, 0, 0), (.42, .42, 1.), R.choice(a_), bevel=.03), x, y, h, s))
    P = [box((0, 0, 0), (.42, n * .5 - .08, .22), b_, bevel=.03) for x in range(n)]; area((-4, -5, 6), (0, 0, 0), 3, 560, "#F2FFF8"); area((5, 1, 4), (0, 0, 0), 2, 200, "#FFE0A0"); c = Cam(46, 4)
    def up(t):
        s = ease((t - .22) / .3); q = ease((t - .48) / .28)
        for o, x, y, h, k in A: z = h * (1 + (k - 1) * q); o.scale = (1, 1, z); o.location = ((x - 2) * .5 - 1.25 * (1 - s), (y - 2) * .5, z / 2)
        for i, o in enumerate(P): o.location = ((i - 2) * .5 + 1.9 * (1 - s), 0, .12 + 1.9 * math.sin(pi * min(1, s)) * .5 + (1.6 * s if s < 1 else 1.6) * (1 - q)); f = 1 - q; o.scale = (1, 1, max(.02, f)); o.hide_render = q > .97
        c.at((-3. + 1.6 * t, -5.9, 3.7 - .4 * t), (0, 0, .55))
    return up
def tray():
    """memory planning: intermediate results share one block"""
    new(bg="#0B1F19", strength=.6); box((0, 0, -.12), (30, 30, .1), mat("#174B3B", .4), bevel=0); W_, H_ = 6.4, 2.6; rim = mat("#0E2A22", .35, .4); box((0, 0, -.03), (W_, H_, .06), mat("#0A211B", .5), bevel=0)
    for x, y, a, b in ((0, H_ / 2 + .05, W_ + .2, .1), (0, -H_ / 2 - .05, W_ + .2, .1), (W_ / 2 + .05, 0, .1, H_), (-W_ / 2 - .05, 0, .1, H_)): box((x, y, .16), (a, b, .44), rim, bevel=.02)
    B = [(0, 0, 2.6, 1.6, "#EDBE47", 0., .45), (2.6, 0, 1.6, 1.6, "#6FC3E0", .08, .6), (4.2, 0, 2.2, 1.2, "#7FE0A8", .16, .9), (0, 1.6, 4.2, 1., "#C98B5A", .24, 1.2), (4.2, 1.2, 2.2, 1.4, "#E7DFC8", .32, 1.2), (0, 0, 1.7, 1.6, "#D77C9A", .55, 1.2), (1.7, 0, .9, 1.6, "#9C8CE0", .62, 1.2), (2.6, 0, 1.6, 1.6, "#F3D68A", .7, 1.2)]
    O = [(box((0, 0, 0), (w - .08, h - .08, .34), mat(k, .3, coat=.6), bevel=.04), x + w / 2 - W_ / 2, y + h / 2 - H_ / 2, a, b) for x, y, w, h, k, a, b in B]; area((-4, -5, 6), (0, 0, 0), 3, 560, "#F2FFF8"); area((5, 1, 4), (0, 0, 0), 2, 200, "#FFE0A0"); c = Cam(44, 5)
    def up(t):
        for o, x, y, a, b in O: d = ease((t - a) / .16); u = ease((t - b) / .14); o.location = (x, y, .18 + 3.4 * (1 - d) + 3.2 * u); o.hide_render = t < a or u > .98; o.rotation_euler = (0, 0, .25 * (1 - d) + .4 * u)
        c.at((-2.4 + 2. * t, -6.2, 5.2 - .5 * t), (0, 0, .1))
    return up
def devices():
    new(bg="#0B1F19", strength=.6); box((0, 0, -.05), (30, 30, .1), mat("#164A3A", .35), bevel=0); gl, al, gn, ped = mat("#0A0F0E", .12, coat=1.), mat("#C9CDD3", .28, 1.), mat("#1E7A4F", .45), mat("#EDE6D3", .5); on = [mat(k, .3, emit=2.2) for k in ("#EDBE47", "#7FE0A8", "#6FC3E0", "#FF9A6B", "#EDBE47")]; X = [-4.2, -2.1, 0, 2.1, 4.2]; E = []
    for x in X: cyl((x, 0, .35), .82, .7, ped, v=64, bevel=.03)
    def scr(i, *a, **k): E.append((box(*a, gl, **k), box(*a, on[i], **k)))
    box((X[0], 0, 1.35), (.62, .07, 1.25), al, (rad(-10), 0, .2), .06); scr(0, (X[0] + .008, -.045, 1.355), (.54, .02, 1.14), rot=(rad(-10), 0, .2), bevel=.03)
    box((X[1], 0, .8), (1.15, .8, .06), al, bevel=.03); box((X[1], .42, 1.18), (1.15, .05, .76), al, (rad(-14), 0, 0), .03); scr(1, (X[1], .385, 1.18), (1.05, .02, .64), rot=(rad(-14), 0, 0), bevel=.01)
    box((X[2], 0, .76), (1.1, .9, .06), gn, bevel=.02); box((X[2], 0, .84), (.5, .5, .12), al, bevel=.03); scr(2, (X[2], 0, .91), (.3, .3, .02), bevel=0); [box((X[2] + dx, dy, .82), (.16, .12, .07), gl, bevel=.01) for dx in (-.42, .42) for dy in (-.3, 0, .3)]
    cyl((X[3], 0, 1.15), .34, .8, al, v=64, bevel=.05); E.append((ring((X[3], 0, 1.2), .35, .03, gl), ring((X[3], 0, 1.2), .35, .03, on[3]))); cyl((X[3], -.33, 1.4), .1, .1, gl, (pi / 2, 0, 0), 32, .01)
    for k in range(4): box((X[4], 0, .9 + k * .24), (1., .9, .2), gl, bevel=.02); E.append((box((X[4] - .3, -.455, .9 + k * .24), (.3, .01, .04), gl, bevel=0), box((X[4] - .3, -.455, .9 + k * .24), (.3, .01, .04), on[4], bevel=0)))
    area((-4, -6, 6), (0, 0, 1), 3, 620, "#F2FFF8"); area((6, 1, 4), (0, 0, 1), 2, 240, "#FFE0A0"); c = Cam(36, 4)
    def up(t):
        for i, (a, b) in enumerate(E): o = t > .12 + min(i, 4) * .15 + max(0, i - 4) * .03; a.hide_render = o; b.hide_render = not o
        c.at((-5.2 + 6.6 * ease(t), -6.8, 2.7), (-2.1 + 2.5 * ease(t), 0, 1.05))
    return up
def balance():
    new(bg="#0B1F19", strength=.6); br = mat("#E0B244", .22, 1.); box((0, 0, -.05), (30, 30, .1), mat("#174B3B", .4), bevel=0); cyl((0, 0, .1), .9, .2, br, v=64, bevel=.05); cyl((0, 0, 1.6), .08, 3., br, bevel=.01); ball((0, 0, 3.18), .16, br); g = bpy.data.objects.new("beam", None); bpy.context.collection.objects.link(g); g.location = (0, 0, 3.); b = box((0, 0, 0), (4.6, .12, .12), br, bevel=.04); b.parent = g; Z = []
    for s in (-1, 1):
        e = bpy.data.objects.new("pan", None); bpy.context.collection.objects.link(e); K = [cyl((0, 0, -1.5), .82, .06, br, v=64, bevel=.02)] + [rod((0, 0, 0), (.76 * math.cos(a), .76 * math.sin(a), -1.47), .01, br) for a in (.4, 2.5, 4.6)]; R = random.Random(4)
        for i in range(10): r = .3 if s < 0 else .3; a = i * 2.4; q = .13 * math.sqrt(i); m = mat("#6FC3E0" if s < 0 else "#7FE0A8", .3, coat=.6); K.append(box((q * 1.35 * math.cos(a), q * 1.35 * math.sin(a), -1.33 + .27 * (i % 3 == 0)), (.25, .25, .25), m, (0, 0, a), .03))
        for o in K: o.parent = e
        Z.append((e, s))
    area((-4, -5, 6), (0, 0, 1), 3, 560, "#F2FFF8"); area((5, 0, 4), (0, 0, 1), 2, 220, "#FFE0A0"); c = Cam(44, 5)
    def up(t):
        a = .3 * math.cos(t * 9) * math.exp(-t * 3.6); g.rotation_euler = (0, a, 0)
        for e, s in Z: e.location = (s * 2.25 * math.cos(a), 0, 3. - s * 2.25 * math.sin(a)); e.rotation_euler = (0, .12 * math.sin(t * 11 + s) * math.exp(-t * 3), 0)
        c.at((-2.4 + 2.6 * t, -8.2, 2.7), (0, 0, 1.75))
    return up
SHOTS = dict(lift=lift, fuse=fuse, tray=tray, devices=devices, balance=balance)
if __name__ == "__main__": main(SHOTS)
