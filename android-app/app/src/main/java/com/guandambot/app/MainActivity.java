package com.guandambot.app;

import android.app.Activity;
import android.content.Intent;
import android.content.res.Configuration;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.provider.DocumentsContract;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.*;
import java.io.*;
import java.net.*;
import java.util.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final String[] NAMES = {"belief_net.gbnn", "value_net.gbnn", "policy_net.gbnn"};
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private TextView status, model, address;
    private EditText port, seconds;
    private Switch lan;
    private Button choose, defaults, start, stop;
    private volatile boolean running;
    private volatile boolean destroyed;
    private File selected;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        buildUi();
        setBusy(true, "正在准备冠军模型…");
        worker.execute(() -> {
            try {
                File bundled = new File(getFilesDir(), "champion");
                if (!bundled.isDirectory() && !bundled.mkdirs()) throw new IOException("无法创建模型目录");
                for (String name : NAMES) {
                    File dest = new File(bundled, name);
                    if (!dest.isFile() || dest.length() == 0) try (InputStream in = getAssets().open("weights/" + name)) { copy(in, dest); }
                }
                String saved = getPreferences(MODE_PRIVATE).getString("model", bundled.getAbsolutePath());
                File restored = new File(saved);
                selected = complete(restored) ? restored : bundled;
                String restoredName = selected.equals(bundled) ? "内置冠军" : getPreferences(MODE_PRIVATE).getString("model_name", "已导入模型");
                ui(() -> { model.setText("模型：" + restoredName); setBusy(false, "服务未启动"); });
            } catch (Exception e) { ui(() -> setBusy(true, "模型准备失败：" + e.getMessage())); }
        });
    }

    private int dp(int n) { return (int)(n * getResources().getDisplayMetrics().density + .5f); }
    private TextView label(String text, int size, int color) {
        TextView t = new TextView(this); t.setText(text); t.setTextSize(size); t.setTextColor(color); return t;
    }
    private void add(LinearLayout parent, View child, int top) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2); lp.topMargin = dp(top); parent.addView(child, lp);
    }
    private Button button(String text) { Button b = new Button(this); b.setText(text); b.setAllCaps(false); return b; }
    private EditText number(String hint, String value) {
        EditText e = new EditText(this); e.setSingleLine(true); e.setHint(hint); e.setText(value); e.setInputType(2); return e;
    }
    private void buildUi() {
        ScrollView scroll = new ScrollView(this); scroll.setFillViewport(true);
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setPadding(dp(24),dp(28),dp(24),dp(28)); root.setBackgroundColor(Color.rgb(246,248,252)); scroll.addView(root);
        TextView title = label("GuandamBot", 28, Color.rgb(24,36,62)); title.setTypeface(null, Typeface.BOLD); add(root,title,0);
        add(root,label("掼蛋 AI 服务控制台",15,Color.DKGRAY),4);
        status=label("服务未启动",16,Color.DKGRAY); add(root,status,24);
        model=label("模型：正在准备…",15,Color.rgb(24,36,62)); model.setTextIsSelectable(true); add(root,model,24);
        choose=button("选择模型文件夹"); add(root,choose,8);
        defaults=button("使用内置冠军模型"); add(root,defaults,4);
        add(root,label("端口",14,Color.DKGRAY),16); port=number("端口","8788"); add(root,port,0);
        add(root,label("最长思考时间（秒，1–18）",14,Color.DKGRAY),12); seconds=number("秒","18"); add(root,seconds,0);
        lan=new Switch(this); lan.setText("允许局域网访问"); lan.setChecked(true); add(root,lan,12);
        start=button("启动服务"); add(root,start,18); stop=button("停止服务"); add(root,stop,4);
        address=label("接口地址：启动后显示",14,Color.rgb(36,70,120)); address.setTextIsSelectable(true); add(root,address,20);
        TextView hint=label("请保持应用在前台运行。局域网接口没有认证，仅供可信网络使用。停止后可切换模型。",13,Color.DKGRAY); add(root,hint,18);
        setContentView(scroll);
        choose.setOnClickListener(v -> { Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE); i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION); startActivityForResult(i, 100); });
        defaults.setOnClickListener(v -> { selected = new File(getFilesDir(),"champion"); getPreferences(MODE_PRIVATE).edit().putString("model",selected.getAbsolutePath()).putString("model_name","内置冠军").apply(); model.setText("模型：内置冠军"); });
        start.setOnClickListener(v -> startBot());
        stop.setOnClickListener(v -> stopBot());
    }
    private void setBusy(boolean busy, String text) {
        if (running) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        status.setText(text); status.setTextColor(running ? Color.rgb(28,126,75) : Color.DKGRAY);
        choose.setEnabled(!busy && !running); defaults.setEnabled(!busy && !running); start.setEnabled(!busy && !running && selected != null);
        stop.setEnabled(!busy && running); port.setEnabled(!busy && !running); seconds.setEnabled(!busy && !running); lan.setEnabled(!busy && !running);
    }
    private void startBot() {
        final int p, s;
        try { p=Integer.parseInt(port.getText().toString()); s=Integer.parseInt(seconds.getText().toString()); if(p<1 || p>65535 || s<1 || s>18) throw new NumberFormatException(); }
        catch (NumberFormatException e) { Toast.makeText(this,"请输入有效端口和 1–18 秒",Toast.LENGTH_LONG).show(); return; }
        final boolean expose=lan.isChecked(); final File dir=selected;
        setBusy(true,"正在加载模型并启动…");
        worker.execute(() -> {
            String result;
            try { result=BotNative.start(dir.getAbsolutePath(),p,expose,s); } catch (Throwable e) { result="启动失败："+e.getMessage(); }
            final String message=result;
            if (destroyed && message.isEmpty()) { BotNative.stop(); return; }
            ui(() -> { running=message.isEmpty(); setBusy(false,running ? "服务运行中 · 三个模型已加载" : message);
                address.setText(running ? "接口地址：http://"+(expose ? localAddress() : "127.0.0.1")+":"+p+"/v1" : "接口地址：启动后显示"); });
        });
    }
    private void stopBot() {
        setBusy(true,"正在停止服务…");
        worker.execute(() -> { BotNative.stop(); ui(() -> { running=false; setBusy(false,"服务已停止"); address.setText("接口地址：启动后显示"); }); });
    }
    private String localAddress() {
        try { for (NetworkInterface n : Collections.list(NetworkInterface.getNetworkInterfaces())) if (n.isUp() && !n.isLoopback()) for (InetAddress a : Collections.list(n.getInetAddresses())) if (a instanceof Inet4Address && a.isSiteLocalAddress()) return a.getHostAddress(); }
        catch (Exception ignored) {} return "<手机局域网IP>";
    }
    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request,result,data);
        if(request!=100 || result!=RESULT_OK || data==null || data.getData()==null) return;
        Uri tree=data.getData(); setBusy(true,"正在导入模型…");
        worker.execute(() -> {
            File dest=new File(getFilesDir(),"model-"+UUID.randomUUID());
            try {
                if(!dest.mkdirs()) throw new IOException("无法创建模型目录");
                String displayName="已导入模型";
                Uri root=DocumentsContract.buildDocumentUriUsingTree(tree,DocumentsContract.getTreeDocumentId(tree));
                try(Cursor folder=getContentResolver().query(root,new String[]{DocumentsContract.Document.COLUMN_DISPLAY_NAME},null,null,null)) {
                    if(folder!=null && folder.moveToFirst() && folder.getString(0)!=null) displayName=folder.getString(0);
                }
                Uri children=DocumentsContract.buildChildDocumentsUriUsingTree(tree,DocumentsContract.getTreeDocumentId(tree));
                Map<String,Uri> found=new HashMap<>();
                try(Cursor c=getContentResolver().query(children,new String[]{DocumentsContract.Document.COLUMN_DOCUMENT_ID,DocumentsContract.Document.COLUMN_DISPLAY_NAME},null,null,null)) {
                    if(c==null) throw new IOException("无法读取所选目录");
                    while(c.moveToNext()) found.put(c.getString(1),DocumentsContract.buildDocumentUriUsingTree(tree,c.getString(0)));
                }
                for(String name:NAMES) { Uri file=found.get(name); if(file==null) throw new IOException("缺少 "+name); try(InputStream in=getContentResolver().openInputStream(file)) { if(in==null) throw new IOException("无法读取 "+name); copy(in,new File(dest,name)); } }
                selected=dest; getPreferences(MODE_PRIVATE).edit().putString("model",dest.getAbsolutePath()).putString("model_name",displayName).apply();
                final String selectedName=displayName;
                ui(() -> { model.setText("模型："+selectedName); setBusy(false,"模型已导入，等待启动"); });
            } catch(Exception e) { for(String n:NAMES) new File(dest,n).delete(); dest.delete(); ui(() -> { setBusy(false,"导入失败："+e.getMessage()); }); }
        });
    }
    private static boolean complete(File dir) { for(String n:NAMES) if(!new File(dir,n).isFile()) return false; return true; }
    private static void copy(InputStream in, File dest) throws IOException {
        try(OutputStream out=new FileOutputStream(dest)) { byte[] buf=new byte[65536]; long total=0; int n; while((n=in.read(buf))!=-1) { total+=n; if(total>100L*1024*1024) throw new IOException("模型文件过大"); out.write(buf,0,n); } }
    }
    private void ui(Runnable r) { if(!destroyed) runOnUiThread(() -> { if(!destroyed) r.run(); }); }
    @Override public void onConfigurationChanged(Configuration c) { super.onConfigurationChanged(c); }
    @Override protected void onDestroy() { destroyed=true; worker.execute(BotNative::stop); worker.shutdown(); super.onDestroy(); }
}
