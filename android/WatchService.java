package cn.tigerboard.dragon;

import android.app.*;
import android.content.Intent;
import android.os.*;
import java.io.*;
import java.net.*;
import java.util.concurrent.*;
import org.json.*;

/** Opt-in, time-bounded monitoring over the same private connection as the dashboard. */
public final class WatchService extends Service {
    static volatile String session;
    static volatile boolean active;
    private final ScheduledExecutorService worker = Executors.newSingleThreadScheduledExecutor();
    private NotificationManager manager;
    private long until, since;
    private long last;
    private boolean offline;

    @Override public IBinder onBind(Intent intent) { return null; }

    private Notification notice(String channel, String title, String body) {
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this,MainActivity.class)
            .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP | Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder b = new Notification.Builder(this, channel)
            .setSmallIcon(android.R.drawable.ic_dialog_info).setContentTitle(title)
            .setContentText(body).setStyle(new Notification.BigTextStyle().bigText(body))
            .setContentIntent(open).setVisibility(Notification.VISIBILITY_PRIVATE);
        if ("watch".equals(channel)) {
            PendingIntent stop = PendingIntent.getService(this, 1,
                new Intent(this,WatchService.class).setAction("stop"), PendingIntent.FLAG_IMMUTABLE);
            b.setOngoing(true).addAction(new Notification.Action.Builder(
                android.R.drawable.ic_delete, "停止盯盘", stop).build());
        } else b.setAutoCancel(true);
        return b.build();
    }

    @Override public void onCreate() {
        super.onCreate();
        manager = getSystemService(NotificationManager.class);
        manager.createNotificationChannel(new NotificationChannel("watch","盯盘状态",NotificationManager.IMPORTANCE_LOW));
        manager.createNotificationChannel(new NotificationChannel("alerts","行情与价格提醒",NotificationManager.IMPORTANCE_HIGH));
    }

    @Override public int onStartCommand(Intent intent, int flags, int id) {
        if (intent == null || "stop".equals(intent.getAction()) || session == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (!active) {
            active = true;
            until = SystemClock.elapsedRealtime() + 170 * 60000L;
            since = System.currentTimeMillis()/1000 - 5;
            startForeground(1,notice("watch","猎龙台正在盯盘","每 15 秒检查一次，最长 170 分钟"));
            worker.scheduleWithFixedDelay(this::poll,0,15,TimeUnit.SECONDS);
        }
        return START_NOT_STICKY;
    }

    private void poll() {
        if (SystemClock.elapsedRealtime() >= until || session == null) {
            stopSelf();
            return;
        }
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection)new URL("http://PRIVATE_HOST/api/android-alerts").openConnection();
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(6000);
            c.setReadTimeout(6000);
            c.setUseCaches(false);
            c.setRequestProperty("Authorization","Bearer "+session);
            if (c.getResponseCode()==401) { stopSelf(); return; }
            if (c.getResponseCode()!=200) throw new IOException();
            StringBuilder body = new StringBuilder();
            try (BufferedReader in = new BufferedReader(new InputStreamReader(c.getInputStream(),"UTF-8"))) {
                String line;
                while ((line=in.readLine())!=null) body.append(line);
            }
            JSONObject data = new JSONObject(body.toString());
            JSONArray rows = data.getJSONArray("events");
            if (!active) return;
            if (offline) manager.notify(1,notice("watch","猎龙台正在盯盘","已恢复连接"));
            offline = false;
            for(int i=0;i<rows.length();i++) {
                JSONArray r = rows.getJSONArray(i);
                long id = r.getLong(0);
                if (id<=last) continue;
                last = id;
                if (r.getLong(1)<since || data.getLong("now")-r.getLong(1)>120) continue;
                manager.notify("market",(int)id, notice("alerts","猎龙台提醒",r.getString(2)));
            }
        } catch (Exception e) {
            if (active && !offline) manager.notify(1,notice("watch","盯盘连接中断","请检查 Tailscale，正在重试"));
            offline = true;
        } finally {
            if(c!=null)c.disconnect();
        }
    }

    @Override public void onTimeout(int id,int type) { stopSelf(); }

    @Override public void onDestroy() {
        active=false;
        session=null;
        worker.shutdownNow();
        stopForeground(STOP_FOREGROUND_REMOVE);
        super.onDestroy();
    }
}
