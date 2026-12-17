import java.io.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws IOException {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        int count = Integer.parseInt(br.readLine().trim());
        StringTokenizer st = new StringTokenizer(br.readLine());
        long total = 0L;
        while (count-- > 0) {
            long v = Long.parseLong(st.nextToken());
            total += (v & 1) == 0 ? v : 0;
        }
        PrintWriter out = new PrintWriter(System.out);
        out.println(total);
        out.flush();
    }
}
