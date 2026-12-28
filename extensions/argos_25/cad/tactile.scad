/*
 ARGOS 2.5   /   Instrumented shoe  ·  dimensional study, millimetres.
 Origin = original foot centre. R_calf,pad = RotY(45 deg).
 part=-1 shows all components; set explode=1 for a disassembly study.
 Slide variables sx,sy,sz in pad coordinates. Never use them to animate data.
*/
part = -1;
explode = 0;
sx = 0; sy = 0; sz = 0;
$fn = 48;
pitchX = 22; pitchY = 20;
sphereR = 14; treadZ = -15;
spigot = [35.6,30.8];
assert(abs(sx)<=3 && abs(sy)<=3 && sz>=-1 && sz<=5);
module four(){for(i=[-1,1],j=[-1,1])translate([i*pitchX/2,j*pitchY/2,0])children();}
module slab(W,H,Z,T,R){
  hull()for(x=[-1,1],y=[-1,1])translate([x*(W/2-R),y*(H/2-R),Z])cylinder(r=R,h=T);
}
module screws(z,h,r=1.25){for(i=[-1,1],j=[-1,1])translate([i*18,j*16,z])cylinder(h=h,r=r);}
module ankle(){
  // Collar encloses visual mesh after the distal 35 mm end cap is exchanged.
  difference(){
    hull(){
      translate([-3,0,7])slab(36,28,0,1,5);
      rotate([0,-45,0])translate([7.9,0,35])slab(40.4,35.4,0,10,3);
    }
    rotate([0,-45,0]){
      translate([7.9-spigot[0]/2,-spigot[1]/2,35])cube([spigot[0],spigot[1],30]);
      translate([9,0,40])rotate([90,0,0])cylinder(r=1.6,h=44,center=true);
    }
    translate([0,0,-13])cube([100,100,40],center=true);
    screws(6,3,2.3);
  }
}
module flange(){
  difference(){
    slab(46,42,5,2,7);
    screws(4,4);
    translate([-1,-3,4])cube([13,6,4]);
  }
}
module board(){
  difference(){slab(42,38,3.5,1.5,6);screws(3,3,1.45);}
}
module hall(){four()translate([0,0,2.85])cube([4,4,1.3],center=true);}
module spring(){
  // Four bonded shear islands with blind-ended magnet bores.
  four()difference(){
    translate([0,0,-7])cylinder(r=7,h=10.5);
    translate([0,0,2.85])cube([4.3,4.3,1.7],center=true);
    translate([0,0,-7.01])cylinder(r=2.58,h=1.53);
  }
}
module magnet(){four()translate([0,0,-7])cylinder(r=2.5,h=1.5);}
module carrier(){
  difference(){slab(46,42,-10,3,7);translate([0,0,-11])cylinder(r=4,h=6);}
}
module tread(){
  intersection(){
    union(){four()translate([0,0,treadZ])sphere(r=sphereR);}
    translate([-30,-30,-32])cube([60,60,22]);
  }
}
module stop(){
  // Hard stops on centre lines. Gap to carrier = 5 mm in neutral pose.
  for(i=[-1,1])translate([0,i*14,-2])cylinder(r=2.3,h=5.5);
}
module hardware(){
  for(i=[-1,1],j=[-1,1]){
    translate([i*18,j*16,2.2])cylinder(r=1.15,h=5.1);
    translate([i*18,j*16,7.0])cylinder(r=2.1,h=1.2,$fn=6);
  }
}
module piece(index,shift,c,moving=false){
 if(part==-1||part==index)
  color(c)translate([0,0,shift*explode])translate(moving?[sx,sy,sz]:[0,0,0])children();
}
piece(0,37,"#343d56")ankle();
piece(1,24,"#938dcc")flange();
piece(2,15,"#11766a")board();
piece(3,11,"#171827")hall();
piece(4,1,"#7c65db")spring();
piece(5,-6,"#ffd076",true)magnet();
piece(6,-14,"#b7bcc9",true)carrier();
piece(7,-27,"#252636",true)tread();
piece(8,8,"#fca646")stop();
piece(9,30,"#c9d1e6")hardware();
