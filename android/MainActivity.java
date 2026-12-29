package cn.tigerboard.dragon;

import android.app.Activity;
import android.content.Intent;
import android.app.NotificationManager;
import android.app.AlertDialog;
import android.os.Bundle;
import android.graphics.Color;
import android.net.Uri;
import android.view.*;
import android.webkit.*;
import android.widget.*;
import java.io.ByteArrayInputStream;

public final class MainActivity extends Activity {
    private static final String HOME = "http://PRIVATE_HOST";
    private WebView web;
    private TextView status;

    private boolean allowed(Uri uri) {
        return "http".equals(uri.getScheme()) && "PRIVATE_HOST".equals(uri.getEncodedAuthority());
    }

    private void add(LinearLayout row, String title, String path) {
        Button button = new Button(this, null, android.R.attr.borderlessButtonStyle);
        button.setText(title);
        button.setTextSize(15);
        button.setTextColor(Color.rgb(206, 231, 246));
        button.setOnClickListener(v -> {
            if (path == null) web.reload();
            else web.loadUrl(HOME + path);
        });
        row.addView(button, new LinearLayout.LayoutParams(0,-2,1));
    }

    private void watch() {
        Intent service = new Intent(this,WatchService.class);
        if (WatchService.active) {
            stopService(service);
            Toast.makeText(this,"已停止通知盯盘",Toast.LENGTH_SHORT).show();
            return;
        }
        if (android.os.Build.VERSION.SDK_INT >= 33 && checkSelfPermission(
                "android.permission.POST_NOTIFICATIONS") != 0) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 42);
            return;
        }
        if (!getSystemService(NotificationManager.class).areNotificationsEnabled()) {
            Toast.makeText(this,"请先在系统设置中开启通知",Toast.LENGTH_LONG).show();
            return;
        }
        if (web.getUrl()==null || !allowed(Uri.parse(web.getUrl()))) return;
        web.evaluateJavascript("localStorage.getItem('dragon')", value -> {
            String token = value == null ? "" : value.replace("\"", "");
            if (!token.matches("[a-zA-Z0-9_-]{32,128}")) {
                Toast.makeText(this,"请先登录猎龙台",Toast.LENGTH_SHORT).show();
                return;
            }
            new AlertDialog.Builder(this).setTitle("开启通知盯盘")
                .setMessage("每 15 秒检查云端消息，持续 170 分钟。请保持 Tailscale 在线。系统休眠可能延迟通知。再次点击铃铛或从通知栏停止。")
                .setNegativeButton("取消",null)
                .setPositiveButton("开启",(dialog,which) -> {
                    WatchService.session = token;
                    startForegroundService(service);
                }).show();
        });
    }

    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results) {
        super.onRequestPermissionsResult(code,permissions,results);
        if (code==42 && results.length>0 && results[0]==0) watch();
    }

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.rgb(11, 24, 38));
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            root.setOnApplyWindowInsetsListener((v,i) -> {
                android.graphics.Insets b = i.getInsets(WindowInsets.Type.systemBars()
                    | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                v.setPadding(b.left,b.top,b.right,b.bottom);
                return WindowInsets.CONSUMED;
            });
        }
        LinearLayout bar = new LinearLayout(this);
        add(bar,"实时选股","/");
        add(bar,"研究复盘","/desk/");
        add(bar,"刷新",null);
        ImageButton bell = new ImageButton(this,null,android.R.attr.borderlessButtonStyle);
        bell.setImageResource(android.R.drawable.ic_lock_idle_alarm);
        bell.setColorFilter(Color.WHITE);
        bell.setContentDescription("开启或停止通知盯盘");
        bell.setOnClickListener(v -> watch());
        bar.addView(bell,new LinearLayout.LayoutParams((int)(48*getResources().getDisplayMetrics().density),-1));
        root.addView(bar);
        status = new TextView(this);
        status.setPadding(24,18,24,18);
        status.setText("正在连接私人云端…");
        root.addView(status);
        web = new WebView(this);
        root.addView(web,new LinearLayout.LayoutParams(-1,0,1));
        setContentView(root);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setCacheMode(WebSettings.LOAD_NO_CACHE);
        s.setUserAgentString(s.getUserAgentString()+" DragonAndroid/1");
        web.setWebChromeClient(new WebChromeClient() {
            @Override public void onReceivedTitle(WebView view, String title) {
                if ("猎龙台登录".equals(title)) stopService(new Intent(MainActivity.this,WatchService.class));
            }
        });
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                return !allowed(r.getUrl());
            }
            @Override public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest r) {
                return allowed(r.getUrl()) ? null : new WebResourceResponse("text/plain","UTF-8",
                    new ByteArrayInputStream(new byte[0]));
            }
            @Override public void onPageStarted(WebView v,String url,android.graphics.Bitmap icon) {
                status.setVisibility(View.GONE);
                web.setVisibility(View.VISIBLE);
            }
            @Override public void onReceivedError(WebView v,WebResourceRequest r,WebResourceError e) {
                if (r.isForMainFrame()) {
                    web.setVisibility(View.GONE);
                    status.setText("无法连接猎龙台。请确认 Tailscale 已连接，再点上方「实时选股」重试。");
                    status.setVisibility(View.VISIBLE);
                }
            }
        });
        web.loadUrl(HOME+"/");
    }

    @Override public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override protected void onDestroy() {
        web.destroy();
        super.onDestroy();
    }
}
