package org.roro.merge;
import android.app.Activity; import android.content.*;
import android.graphics.*; import android.os.*; import android.view.*;
import android.widget.*; import android.text.*; import java.io.*; import java.util.*;
import org.roro.merge.runtime.MediaCodecEncoder;
/** Roro Merge: on-device anime generation + procedural animation. Sample-first, thermal guard ease40/stop42. */
public class MainActivity extends Activity {
  TextView status; TextView board; EditText prompt; Runnable autoSearch; Preview preview; Handler h=new Handler(Looper.getMainLooper());
  float tempC(){ Intent i=registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
    return i==null?0:i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,0)/10f; }
  int batt(){ Intent i=registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
    return i==null?-1:i.getIntExtra(BatteryManager.EXTRA_LEVEL,-1); }
  boolean guard(){ float t=tempC();
    if(t>=42){ status.setText("⛔ حرارة "+t+"° — إيقاف لحماية التحكم"); return false; }
    if(t>=40) status.setText("⚠️ حرارة "+t+"° — تخفيف الضغط");
    return true; }
  File bridge(String sub){ File f=new File(getExternalFilesDir(null),"bridge/"+sub); f.mkdirs(); return f; }
  void write(File f,String s){ try{ FileWriter w=new FileWriter(f); w.write(s); w.close(); }catch(Exception e){} }
  protected void onCreate(Bundle b){ super.onCreate(b);
    LinearLayout root=new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL);
    root.setPadding(36,36,36,36); root.setBackgroundColor(Color.rgb(16,18,32));
    TextView title=new TextView(this); title.setText("رورو مدمج — موشن + جين");
    title.setTextColor(Color.WHITE); title.setTextSize(24); root.addView(title);
    status=new TextView(this); status.setTextColor(Color.rgb(180,220,255));
    status.setText("جاهز. عينة أولاً. حرارة "+tempC()+"° بطارية "+batt()+"%");
    root.addView(status);
    prompt=new EditText(this); prompt.setHint("وصف الإطار المفتاحي…");
    prompt.setTextColor(Color.WHITE); prompt.setHintTextColor(Color.GRAY); root.addView(prompt);
    board=new TextView(this); board.setTextColor(Color.rgb(255,230,180));
    board.setText("🔎 اكتب النص وبيشتغل البحث تلقائياً: فهم + مراجع مرخصة محلية أولاً");
    root.addView(board);
    prompt.addTextChangedListener(new TextWatcher(){
      public void beforeTextChanged(CharSequence c,int a,int b,int d){}
      public void onTextChanged(CharSequence c,int a,int b,int d){}
      public void afterTextChanged(Editable e){
        if(autoSearch!=null) h.removeCallbacks(autoSearch);
        autoSearch=()->{ String q=e.toString().trim(); if(q.length()<3) return;
          board.setText("🔎 فهم تلقائي: "+q+"\nمراجع محلية مرخصة من فهرس العينة (sample_library_index.json) أولاً.\nأي مصدر خارجي يحتاج إثبات ترخيص ونسب قبل الاستعمال كمرجع.");
          write(new File(bridge("requests"),"search-"+System.currentTimeMillis()+".json"),
            "{\"type\":\"auto-reference-search\",\"query\":\""+q.replace("\"","")+"\",\"auto\":true,\"gate\":\"licence proof + attribution, sample first\"}");
        };
        h.postDelayed(autoSearch,700); } });
    preview=new Preview(this); root.addView(preview,new LinearLayout.LayoutParams(-1,900));
    Button req=new Button(this); req.setText("فتح محرك التوليد (Gen)");
    req.setOnClickListener(v->{ if(!guard())return; startActivity(new Intent(this,GenActivity.class)); });
    root.addView(req);
    Button sample=new Button(this); sample.setText("عينة تحريك 3 ثواني");
    sample.setOnClickListener(v->{ if(guard()){ preview.start(); status.setText("العينة شغالة — احكم قبل الكامل"); }});
    root.addView(sample);
    Button exp=new Button(this); exp.setText("تصدير MP4 إلى bridge/outbox");
    exp.setOnClickListener(v->{ if(guard()) exportMp4(); });
    root.addView(exp);
    TextView note=new TextView(this); note.setTextColor(Color.GRAY);
    note.setText("Adreno GPU للرندر والتحريك والتصدير GLES/MediaCodec. توليد ONNX بالأوزان الأصلية على CPU حتى يثبت GPU delegate متماسك وآمن. النماذج لا تأتي مع التطبيق: شغّل download-models.sh ثم استورد الأوزان من شاشة Gen. بدون NNAPI وبدون NCNN int8 (ينتج تجريداً). حارس حرارة: تخفيف 40° إيقاف 42°.");
    root.addView(note); setContentView(root); }
  void exportMp4(){ status.setText("تصدير…");
    new Thread(()->{ try{
      File out=new File(bridge("outbox"),"merge-sample.mp4");
      MediaCodecEncoder.Spec spec=new MediaCodecEncoder.Spec();
      spec.width=540; spec.height=960; spec.fps=24;
      MediaCodecEncoder enc=new MediaCodecEncoder(spec,out);
      Surface s=enc.prepare(); Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
      for(int i=0;i<72;i++){ Canvas c=s.lockCanvas(null);
        Preview.drawScene(c,540,960,i/71f,p); s.unlockCanvasAndPost(c); enc.drain(false);
        Thread.sleep(8); }
      enc.drain(true); enc.finish(); enc.release();
      h.post(()->status.setText("تم التصدير: "+out.getAbsolutePath()+" ("+out.length()+" بايت)"));
    }catch(Exception e){ h.post(()->status.setText("خطأ تصدير: "+e.getMessage())); } }).start(); }
  static class Preview extends View { long t0=0;
    Preview(Context c){ super(c); }
    void start(){ t0=System.currentTimeMillis(); invalidate(); }
    protected void onDraw(Canvas c){ super.onDraw(c);
      float t=t0==0?0:Math.min(1,(System.currentTimeMillis()-t0)/3000f);
      drawScene(c,getWidth(),getHeight(),t,new Paint(Paint.ANTI_ALIAS_FLAG));
      if(t0>0&&t<1) postInvalidateDelayed(33); }
    static void drawScene(Canvas c,int W,int H,float t,Paint p){
      p.setShader(new LinearGradient(0,0,0,H,Color.rgb(70,150,255),Color.rgb(255,190,120),Shader.TileMode.CLAMP));
      c.drawRect(0,0,W,H,p); p.setShader(null);
      p.setColor(Color.WHITE); // clouds drift = lively background
      for(int i=0;i<5;i++){ float x=((i*230+t*120)%(W+200))-100, y=80+i*70;
        c.drawCircle(x,y,46,p); c.drawCircle(x+50,y+8,36,p); }
      p.setColor(Color.rgb(90,70,60)); c.drawRect(0,H*0.72f,W,H,p); // school fence base
      p.setColor(Color.rgb(60,50,45));
      for(int x=0;x<W;x+=42) c.drawRect(x,H*0.60f,x+10,H*0.78f,p);
      float cx=W/2f, bob=(float)Math.sin(t*Math.PI*2)*8;
      p.setColor(Color.rgb(20,45,120)); c.drawRoundRect(cx-90,H*0.52f+bob,cx+90,H*0.86f,40,40,p); // uniform
      p.setColor(Color.rgb(245,205,160)); c.drawCircle(cx,H*0.44f+bob,62,p); // face
      p.setColor(Color.rgb(235,200,90)); c.drawArc(cx-70,H*0.44f-78+bob,cx+70,H*0.44f+40+bob,180,180,true,p); // blonde hair
      p.setColor(Color.rgb(20,110,255)); // blue eyes looking up
      c.drawCircle(cx-26,H*0.44f-14+bob,10,p); c.drawCircle(cx+26,H*0.44f-14+bob,10,p);
      p.setColor(Color.WHITE);
      for(int i=0;i<24;i++){ float x=(i*97+t*60)%W, y=(i*61+t*180)%H; c.drawCircle(x,y,3,p); } } }
}
