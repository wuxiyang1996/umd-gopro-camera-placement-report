import * as T from './three.js';

const RAD = Math.PI / 180;
const xyz = (x,y,z) => new T.Vector3(x,z,-y);
const mat = color => new T.MeshLambertMaterial({color});
const box = new T.BoxGeometry(1,1,1);
const cylinder = new T.CylinderGeometry(.5,.5,1,28);
const sphere = new T.SphereGeometry(.5,12,8);
const colors = {person:mat(0xf1ab3d),vehicle:mat(0x438c9c),skin:mat(0xbc855e),dark:mat(0x354f56),window:mat(0x305d69)};

function part(group,geometry,material,x,y,z,l,h,w){
  const m = new T.Mesh(geometry,material);
  m.position.set(x,y,z);m.scale.set(l,h,w);group.add(m);
}
function body(type, d, detailed){
  const root = new T.Group(), [l,w,h]=d;
  if(!detailed){part(root,type===0?cylinder:box,type===0?colors.person:colors.vehicle,0,h/2,0,l,h,w);return root;}
  if(type===0){
    part(root,sphere,colors.skin,0,h*.91,0,.26,.30,.26);
    part(root,cylinder,colors.person,0,h*.62,0,.37,.63,.45);
    for(const side of [-1,1]){
      part(root,box,colors.dark,side*.105,.4,0,.16,.8,.19);
      part(root,cylinder,colors.person,side*.24,.99,0,.11,.56,.11);
    }
  }else{
    part(root,box,colors.vehicle,0,h*.36,0,l,h*.48,w);
    part(root,box,colors.window,type===1?-.04*l:0,h*.70,0,l*(type===1?.56:.93),h*.47,w*.87);
    part(root,box,colors.vehicle,type===1?-.04*l:0,h*.94,0,l*(type===1?.53:.94),h*.10,w*.90);
    for(const side of [-1,1])for(const end of [-1,1]){
      const wheel=new T.Mesh(cylinder,colors.dark);wheel.position.set(end*l*.31,h*.18,side*w*.485);
      wheel.scale.set(h*.35,.13,h*.35);wheel.rotation.x=Math.PI/2;root.add(wheel);
    }
  }
  return root;
}

function makeRig(color){
  const root = new T.Group(), material=new T.MeshBasicMaterial({color});
  part(root,box,material,0,0,.05,.44,.30,.35);
  const points=[], corners=[[-.72,-.40,-.95],[-.72,.40,-.95],[.72,.40,-.95],[.72,-.40,-.95]].map(p=>new T.Vector3(...p));
  for(let i=0;i<4;i++)points.push(new T.Vector3(),corners[i],corners[i],corners[(i+1)%4]);
  root.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(points),new T.LineBasicMaterial({color})));
  return root;
}
function crosswalkTexture(){
  const canvas=document.createElement('canvas');canvas.width=canvas.height=64;
  const c=canvas.getContext('2d');c.fillStyle='#687674';c.fillRect(0,0,64,64);c.fillStyle='#eef1e6';c.fillRect(0,0,64,30);
  const t=new T.CanvasTexture(canvas);t.wrapS=t.wrapT=T.RepeatWrapping;t.repeat.set(.78,.78);t.colorSpace=T.SRGBColorSpace;return t;
}
function camera(angle=90){return new T.PerspectiveCamera(2*Math.atan(Math.tan(angle*RAD/2)*9/16)/RAD,16/9,.055,220);}
function orient(object,position,yaw,pitch,roll=0){
  object.position.copy(xyz(...position));object.rotation.set(-pitch*RAD,-yaw*RAD,-roll*RAD,'YXZ');
}
export class Scene {
  constructor(canvas,dimensions){
    this.renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'low-power'});
    this.renderer.setPixelRatio(Math.min(1.75,window.devicePixelRatio||1));
    this.dimensions=dimensions;this.scene=new T.Scene();this.scene.background=new T.Color(0xdce7e5);
    this.scene.fog=new T.Fog(0xdce7e5,50,140);
    this.scene.add(new T.HemisphereLight(0xffffff,0xd6cbb4,2.05));
    const sun=new T.DirectionalLight(0xfff1d1,1.8);sun.position.set(-5,16,8);this.scene.add(sun);
    const ground=new T.Mesh(new T.PlaneGeometry(320,320),new T.MeshBasicMaterial({color:0xcbd9ca}));ground.rotation.x=-Math.PI/2;ground.position.y=-.10;this.scene.add(ground);
    this.grid=new T.GridHelper(100,50,0x748f88,0xb2c4b9);this.grid.position.y=-.08;this.scene.add(this.grid);
    this.original=camera();this.candidate=camera();this.orbit=new T.PerspectiveCamera(41,16/9,.1,235);
    this.controls=new T.OrbitControls(this.orbit,canvas);this.controls.maxPolarAngle=Math.PI*.48;this.controls.minDistance=4;this.controls.maxDistance=85;
    this.controls.addEventListener('change',()=>this.draw());
    this.rigs=[makeRig(0x197c6a),makeRig(0xc15b32)];this.scene.add(...this.rigs);
    this.map=new T.Group();this.scene.add(this.map);
    this.crossing=crosswalkTexture();
    this.mapMats={road:new T.MeshBasicMaterial({color:0x687674,side:T.DoubleSide}),sidewalk:new T.MeshBasicMaterial({color:0xccbfa5,side:T.DoubleSide}),rail:new T.MeshBasicMaterial({color:0xa78d71,side:T.DoubleSide}),crosswalk:new T.MeshBasicMaterial({map:this.crossing,side:T.DoubleSide})};
    this.edge=new T.LineBasicMaterial({color:0x9bb3a7});this.marker=new T.MeshBasicMaterial({color:0x456d62});
    this.actorPools=new Map();this.mode='orbit';this.detailed=false;
    new ResizeObserver(()=>{const r=canvas.getBoundingClientRect();if(r.width&&r.height){this.renderer.setSize(r.width,r.height,false);this.orbit.aspect=r.width/r.height;this.orbit.updateProjectionMatrix();this.draw();}}).observe(canvas);
  }
  load(site){
    this.site=site;
    for(const item of this.map.children.slice()){this.map.remove(item);item.geometry.dispose();}
    for(const poly of site.polygons){
      const pts=poly.points;if(!pts||pts.length<3)continue;
      const shape=new T.Shape();shape.moveTo(...pts[0]);for(const pt of pts.slice(1))shape.lineTo(...pt);shape.closePath();
      const face=new T.Mesh(new T.ShapeGeometry(shape),this.mapMats[poly.kind]||this.mapMats.road);face.rotation.x=-Math.PI/2;
      face.position.y=({road:0,sidewalk:.018,rail:.021,crosswalk:.029})[poly.kind]||0;this.map.add(face);
      if(poly.kind!=='road'){
        const outline=pts.concat([pts[0]]).map(p=>xyz(p[0],p[1],.038));
        this.map.add(new T.Line(new T.BufferGeometry().setFromPoints(outline),this.edge));
      }
    }
    for(const pt of site.landmarks){
      const marker=new T.Mesh(new T.CircleGeometry(.10,10),this.marker);marker.rotation.x=-Math.PI/2;marker.position.copy(xyz(pt[0],pt[1],.046));this.map.add(marker);
    }
    this.controls.target.set(0,.3,-10);this.orbit.position.set(11,13,10);this.controls.update();
    this.apply('orbit',site.poses.occlusion);
  }
  apply(mode,pose){
    this.mode=mode;this.activePose=pose;this.controls.enabled=mode==='orbit';
    orient(this.candidate,pose.position,pose.yaw,pose.pitch);
    orient(this.rigs[1],pose.position,pose.yaw,pose.pitch);
    for(const rig of this.rigs)rig.visible=mode==='orbit';
    this.draw();
  }
  frame(row,detailed){
    if(!row||!this.site)return;
    const base=this.site.poses.baseline;
    orient(this.original,base.position,base.yaw+row[1]/100,base.pitch+row[2]/100,row[3]/100);
    orient(this.rigs[0],base.position,base.yaw+row[1]/100,base.pitch+row[2]/100,row[3]/100);
    const used=new Map(), flat=row[4];
    for(let i=0;i<flat.length;i+=4){
      const k=flat[i],key=k+(detailed?4:0),list=this.actorPools.get(key)||[],n=used.get(key)||0;
      this.actorPools.set(key,list);
      if(!list[n]){list[n]=body(k,this.dimensions[k],detailed);this.scene.add(list[n]);}
      const obj=list[n];obj.position.copy(xyz(flat[i+1]/100,flat[i+2]/100,0));obj.rotation.y=flat[i+3]*RAD;obj.visible=true;used.set(key,n+1);
    }
    for(const [key,bucket] of this.actorPools)for(let n=used.get(key)||0;n<bucket.length;n++)bucket[n].visible=false;
    this.draw();
  }
  draw(){
    if(this.site)this.renderer.render(this.scene,this.mode==='orbit'?this.orbit:this.mode==='current'?this.original:this.candidate);
  }
}
