"""Build both MJCFs from the team's trial assembly and Rev B VT01 print meshes."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np

SIM = Path(__file__).resolve().parent / 'sim'
# Placement assumptions in the UMI holder frame, in mm
CENTER = 54.522
SHOULDER = 166.
R = 12.8

def v(*values):
    return ' '.join(f'{x:.10g}' for x in values)

def mm(*values):
    return v(*(i/1000 for i in values))

def add(node, tag, **attrs):
    return E.SubElement(node,tag,attrs)

def skin(L):
    # Vertices follow the gel exterior. A tip vertex closes the last ring.
    theta = np.arange(64)*np.pi/32
    rings = [(R,z) for z in np.linspace(0,L,L+1)]
    rings += [(R*np.cos(a),L+R*np.sin(a)) for a in np.arange(1,16)*np.pi/32]
    points = [(r*np.cos(t), r*np.sin(t), z) for r,z in rings for t in theta]
    return np.array(points+[(0,0,L+R)])/1000

def make(L):
    tree = E.parse(SIM/'trial.xml')
    xml = tree.getroot()
    xml.set('model',f'UMI with paired VT01 L{L}')
    assets = xml.find('asset')
    for mesh in list(assets.findall('mesh')):
        if mesh.get('name','').startswith('Trial') or mesh.get('file') in ('left_finger.stl','right_finger.stl'):
            assets.remove(mesh)
    for path in sorted((SIM/'assets').glob('0*.stl')):
        add(assets,'mesh',name=path.stem[:2],file=path.name,scale='.001 .001 .001')
    for side in 'LR':
        add(assets,'mesh',name=f'Mount_{side}',file=f'Mount_{side}.stl',scale='.001 .001 .001')
    add(assets,'mesh',name='skin',vertex=v(*skin(L).ravel()),inertia='convex')
    opt=xml.find('option')
    opt.attrib.update(timestep='.001',noslip_iterations='0',impratio='10')
    for cls,tag,attrs in [
        ('gripper_actuator','position',dict(kp='10000',dampratio='1')),
        ('gripper_rot_actuator','position',dict(kp='240',dampratio='1')),
        ('finger_actuator','position',dict(kp='3200',kv='45',ctrlrange='0 .041722')),
        ('finger_slide','joint',dict(range='0 .041722',damping='2',stiffness='0',frictionloss='0'))]:
        xml.find(f".//default[@class='{cls}']/{tag}").attrib.update(attrs)
    world=xml.find('worldbody')
    root=world.find('body')
    root.attrib.update(name='wrist',quat='0 1 0 0',pos=mm(0,0,SHOULDER+L+18),gravcomp='1')
    for joint in root.findall("joint"):
        suffix=joint.get("name")[-1]
        joint.set("axis",dict(x="1 0 0",y="0 -1 0",z="0 0 -1")[suffix])
    add(root,'site',name='mount',quat='1 1 0 0',size='.001',rgba='0 0 0 0')
    add(xml,'statistic',center='0 0 .10',extent='.36')
    vis=add(xml,'visual')
    add(vis,'global',azimuth='115',elevation='-17')
    add(vis,'headlight',ambient='.34 .34 .34',diffuse='.44 .44 .44')
    for g in xml.findall(".//geom[@class='collision']"):
        g.set('rgba','0 0 0 0')
    eq=add(xml,'equality')
    add(eq,'joint',joint1='left_finger_joint',joint2='right_finger_joint',solref='.003 1')
    sensor=add(xml,'sensor')
    for word,side,sign in [('left','L',-1),('right','R',1)]:
        h=root.find(f"body[@name='{word}_finger_holder']")
        h.set('gravcomp','1')
        for g in list(h):
            if g.get('name','').startswith(('view_Trial','pad_','face_','root_')):
                h.remove(g)
        x=sign*CENTER
        add(h,'geom',mesh=f'Mount_{side}',rgba='.64 .73 .8 1',**{'class':'visual'})
        add(h,'geom',type='box',pos=mm(sign*62.511,101.875,-3),size=mm(18.489,23.625,12.5),
            name=f'mount_{side}',rgba='0 0 0 0',group='3')
        # Concept adapter joins the stock holder to the 14 x 16 mm coupon section.
        add(h,'geom',name=f'bridge_{side}',type='box',pos=mm(x,(125.5+SHOULDER-19)/2,-3),
            size=mm(7,(SHOULDER-19-125.5)/2,8),rgba='.84 .52 .18 1')
        a=add(h,'body',name=f'vt_{side}',pos=mm(x,SHOULDER,-3),quat='1 -1 0 0',gravcomp='1')
        add(a,'inertial',pos='0 0 -.012',mass='.026',diaginertia='9e-6 9e-6 3e-6')
        # Undo the bed rotations and centering used in Rev B build.py flat().
        for n,px,pz,q,c in [('01',-12.4,-25.1,'1 0 1 0','.14 .21 .29 1'),
                             ('02',12.4,-25.1,'1 0 -1 0','.28 .39 .49 1'),
                             ('03',0,-.25,'0 0 1 0','.36 .67 .70 1')]:
            add(a,'geom',mesh=n,pos=mm(px,0,pz),quat=q,rgba=c,**{'class':'visual'})
        invisible=dict(rgba='0 0 0 0',group='3')
        add(a,'geom',name=f'socket_{side}',type='box',pos=mm(0,0,-25.1),size=mm(12.4,15,11.9),**invisible)
        add(a,'geom',name=f'collar_{side}',type='cylinder',pos=mm(0,0,-6.625),size=mm(12.65,6.375),**invisible)
        add(a,'geom',name=f'pad_{side}',type='capsule',fromto=mm(0,0,0,0,0,L),size=mm(R),
            priority='2',friction='.75 .001 .00005',solref='.006 1',solimp='.85 .95 .001',
            condim='4',**invisible)
        add(a,'geom',name=f'surface_{side}',mesh='skin',rgba='.13 .18 .22 1',**{'class':'visual'})
        add(sensor,'tactile',name=f'depth_{side}',geom=f'surface_{side}',mesh='skin')
        add(a,'site',name=f'face_{side}',pos=mm(-sign*R,0,L/2),size='.0005',rgba='0 0 0 0')
        add(a,'site',name=f'lens_{side}',pos=mm(0,0,-7.8),size='.001',rgba='0 0 0 0')
    add(world,'light',pos='.5 .3 .65',dir='-.5 -.3 -.65',diffuse='.55 .55 .55')
    add(world,'geom',name='table',type='plane',size='3 3 .02',rgba='.62 .71 .77 1')
    block=add(world,'body',name='block',pos='0 -.003 .012')
    add(block,'freejoint',name='object_pose')
    add(block,'geom',name='object',type='box',size='.015 .012 .012',mass='.04',
        rgba='.96 .45 .11 1',friction='.55 .001 .0001',solref='.004 1')
    add(world,'site',name='goal',type='box',size='.02 .017 .0001',pos='.08 -.003 .0003',rgba='.15 .6 .44 .65')
    E.indent(tree)
    tree.write(SIM/f'L{L}.xml',encoding='unicode')

if __name__=='__main__':
    for length in [10,20]:
        make(length)
