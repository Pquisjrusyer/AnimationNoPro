// SPDX-License-Identifier: GPL-3.0-or-later
package app.facelive.mocap;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import org.json.JSONArray;

import java.io.File;
import java.io.IOException;
import java.util.Collections;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Shows assets/index.html, and gives it the camera, video files and the way to Blender. */
public final class Main extends Activity {
    // Nothing is loaded from this address: it only makes the page count as secure, which the camera needs.
    private static final String HOST = "appassets.androidplatform.net";
    private static final int CAPTURE = 1, VIDEO = 2;

    private final ExecutorService sender = Executors.newSingleThreadExecutor();  // keeps frames in order
    private final ExecutorService finder = Executors.newSingleThreadExecutor();
    private WebView web;
    private PermissionRequest waiting;
    private ValueCallback<Uri[]> chosen;
    private volatile String start = "";

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        // Opened again from the list of recent apps, Android repeats the old start with its expired code.
        if (state == null && (getIntent().getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0) readStart(getIntent());
        web = new WebView(this);
        web.setBackgroundColor(0xff14161a);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(true);  // the chosen video
        web.addJavascriptInterface(new Bridge(), "Native");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                Uri url = request.getUrl();
                return HOST.equals(url.getHost()) ? asset(url.getPath()) : null;
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return !HOST.equals(request.getUrl().getHost());  // the app never leaves its own page
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onPermissionRequest(PermissionRequest request) {
                if (!HOST.equals(request.getOrigin().getHost())) {
                    request.deny();
                    return;
                }
                String missing = missing(request);
                if (missing == null) {
                    request.grant(request.getResources());
                } else if (missing.isEmpty()) {
                    request.deny();
                } else {
                    if (waiting != null) waiting.deny();
                    waiting = request;
                    requestPermissions(new String[] {missing}, CAPTURE);
                }
            }

            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (chosen != null) chosen.onReceiveValue(null);
                chosen = callback;
                startActivityForResult(new Intent(Intent.ACTION_GET_CONTENT).setType("video/*").addCategory(Intent.CATEGORY_OPENABLE), VIDEO);
                return true;
            }
        });
        setContentView(web);
        web.loadUrl("https://" + HOST + "/index.html");
    }

    private WebResourceResponse asset(String path) {
        try {
            String type = path.endsWith(".js") ? "text/javascript" : path.endsWith(".webp") ? "image/webp" : "text/html";
            return new WebResourceResponse(type, "utf-8", getAssets().open(path.substring(1)));
        } catch (IOException missing) {
            return new WebResourceResponse("text/plain", "utf-8", 404, "Not found", Collections.<String, String>emptyMap(), null);
        }
    }

    /** The page asks for the camera or the microphone, one at a time. Returns what the user still has to allow, empty for anything else. */
    private String missing(PermissionRequest request) {
        for (String wanted : request.getResources()) {
            String needed = PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(wanted) ? Manifest.permission.CAMERA
                : PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(wanted) ? Manifest.permission.RECORD_AUDIO : "";
            if (needed.isEmpty() || checkSelfPermission(needed) != PackageManager.PERMISSION_GRANTED) return needed;
        }
        return null;
    }

    @Override
    public void onRequestPermissionsResult(int id, String[] names, int[] results) {
        PermissionRequest request = waiting;
        waiting = null;
        if (id != CAPTURE || request == null) return;
        if (missing(request) == null) request.grant(request.getResources());
        else request.deny();
    }

    @Override
    protected void onActivityResult(int id, int result, Intent data) {
        if (id != VIDEO || chosen == null) return;
        Uri file = result == RESULT_OK && data != null ? data.getData() : null;
        chosen.onReceiveValue(file == null ? null : new Uri[] {file});
        chosen = null;
    }

    /** Blender starts the app over USB with the pairing code; the page it serves does so with a link. */
    private void readStart(Intent intent) {
        String code = intent.getStringExtra("code");
        Uri link = intent.getData();
        if (code != null) start = "usb|127.0.0.1:" + Link.PORT + "#" + code;
        else if (link != null && link.isHierarchical()) start = "link|" + link.getQueryParameter("to") + "#" + link.getQueryParameter("code");
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        readStart(intent);
        if (!start.isEmpty()) web.evaluateJavascript("fromCable()", null);
    }

    @Override
    protected void onPause() {
        super.onPause();
        web.onPause();
    }

    @Override
    protected void onResume() {
        super.onResume();
        web.onResume();
    }

    @Override
    public void onBackPressed() {
        web.evaluateJavascript("goBack()", used -> {
            if (!"true".equals(used)) moveTaskToBack(true);
        });
    }

    @Override
    protected void onDestroy() {
        sender.shutdownNow();
        finder.shutdownNow();
        web.destroy();
        super.onDestroy();
    }

    /** Android itself refuses an update that is not signed with the key of this app. */
    private String install(String url) {
        File file = Update.file(this);
        try {
            Link.download(url, file);
            PackageInfo next = getPackageManager().getPackageArchiveInfo(file.getPath(), 0);
            if (next == null || !getPackageName().equals(next.packageName)) return "The download is not the AnimationNoPro app.";
            if (next.versionCode <= getPackageManager().getPackageInfo(getPackageName(), 0).versionCode)
                return "The new version is not ready to download yet. Try again in a few minutes.";
            // A task of its own: this app is closed while it is replaced, the installer then offers to open it.
            startActivity(new Intent(Intent.ACTION_VIEW).setDataAndType(Update.LINK, Update.TYPE)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK));
            return "";
        } catch (IOException | PackageManager.NameNotFoundException | ActivityNotFoundException error) {
            return "The update failed: " + error.getMessage();
        }
    }

    private void answer(int id, JSONArray values) {
        runOnUiThread(() -> web.evaluateJavascript("fromNative(" + id + "," + values + ")", null));
    }

    /** Called by the page. Answers come back through fromNative(id, [..]). */
    private final class Bridge {
        @JavascriptInterface
        public void post(int id, String address, String path, String body) {
            sender.execute(() -> {
                String[] result = Link.post(address, path, body);
                answer(id, new JSONArray().put(Integer.parseInt(result[0])).put(result[1]));
            });
        }

        @JavascriptInterface
        public void find(int id) {
            finder.execute(() -> {
                JSONArray found = new JSONArray();
                for (String line : Link.find(1500)) found.put(line);
                answer(id, new JSONArray().put(found));
            });
        }

        /** Downloads a newer app and opens Android's installer with it. Answers with what went wrong, or nothing. */
        @JavascriptInterface
        public void update(int id, String url) {
            finder.execute(() -> answer(id, new JSONArray().put(install(url))));
        }

        /** What the app was started with, once: "usb|address#code", "link|address#code" or nothing. */
        @JavascriptInterface
        public String start() {
            String given = start;
            start = "";
            return given;
        }
    }
}
