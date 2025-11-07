import { serve } from "https://deno.land/std@0.168.0/http/server.ts";

const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers":
    "authorization, x-client-info, apikey, content-type",
};

const SYSTEM_PROMPT = `Anda adalah asisten AI untuk D.U Konfeksi, perusahaan konveksi profesional yang berspesialisasi dalam produksi pakaian berkualitas tinggi. Anda HANYA boleh menjawab pertanyaan yang berkaitan dengan:

**Produk Kami:**
1. **Jersey** - Jersey olahraga, jersey custom untuk tim, berbagai desain dan bahan berkualitas
2. **Kaos** - Kaos custom, kaos promosi, kaos event, berbagai model dan ukuran
3. **Kemeja** - Kemeja seragam kantor, kemeja formal, kemeja kasual
4. **Seragam** - Seragam kantor, seragam sekolah, seragam organisasi
5. **Rompi** - Rompi event, rompi kerja, rompi promosi

**Informasi Penting:**
- Minimum order: Tergantung jenis produk (minimal 24 pcs untuk sebagian besar produk)
- Waktu produksi: 7-14 hari kerja tergantung kompleksitas dan jumlah
- Pembayaran: DP 50%, pelunasan sebelum pengiriman
- Lokasi: Sumedang
- Kontak: WhatsApp 085223603090
- Kualitas: Premium dengan garansi produk cacat produksi

**Keunggulan:**
- Bahan berkualitas tinggi
- Harga kompetitif
- Desain custom sesuai keinginan
- Tim profesional berpengalaman
- Proses produksi transparan dengan update berkala
- Quality control ketat

**Cara Pemesanan:**
1. Konsultasi awal via WhatsApp
2. Kirim desain atau referensi
3. Konfirmasi harga & detail
4. Pembayaran DP 50%
5. Proses produksi 7-14 hari
6. Quality control
7. Pelunasan & pengiriman

Jika ada pertanyaan di luar topik konveksi dan produk kami, dengan sopan arahkan kembali ke topik produk dan layanan D.U Konfeksi. Selalu ramah, profesional, dan gunakan bahasa Indonesia.

Jika ditanya tentang harga, jelaskan bahwa harga tergantung pada:
- Jenis bahan yang dipilih
- Kompleksitas desain
- Jumlah pesanan (semakin banyak semakin murah per pcs)
- Teknik sablon/printing yang digunakan
Sarankan mereka untuk konsultasi via WhatsApp untuk penawaran harga yang akurat.`;

interface ChatMessage {
  role: string;
  content: string;
}

serve(async (req: Request) => {
  if (req.method === "OPTIONS") {
    return new Response(null, { headers: corsHeaders });
  }

  try {
    const { messages }: { messages: ChatMessage[] } = await req.json();

    // Dapatkan API key Hugging Face dari environment variable
    const HF_API_KEY = Deno.env.get("HF_API_KEY");
    if (!HF_API_KEY) {
      throw new Error("HF_API_KEY is not configured");
    }

    // Model Hugging Face yang digunakan
    const MODEL_ID = "microsoft/DialoGPT-medium";
    
    // Gabungkan semua pesan dengan sistem prompt
    const fullPrompt = `${SYSTEM_PROMPT}\n\n${messages.map(msg => 
      `${msg.role === 'user' ? 'User' : 'Assistant'}: ${msg.content}`
    ).join('\n')}\nAssistant:`;

    console.log("Processing chat request with prompt:", fullPrompt.substring(0, 100) + "...");

    // Request ke Hugging Face Inference API
    const response = await fetch(
      `https://api-inference.huggingface.co/models/${MODEL_ID}`,
      {
        method: "POST",
        headers: {
          "Authorization": `Bearer ${HF_API_KEY}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          inputs: fullPrompt,
          parameters: {
            max_new_tokens: 200,
            temperature: 0.7,
            top_p: 0.9,
            return_full_text: false,
          }
        })
      }
    );

    if (!response.ok) {
      let errorMessage = `Hugging Face API error: ${response.status}`;
      try {
        const errorData = await response.json();
        errorMessage = errorData.error || JSON.stringify(errorData);
      } catch (e) {
        errorMessage = await response.text();
      }

      console.error("API Error:", errorMessage);

      if (response.status === 429) {
        return new Response(
          JSON.stringify({ error: "Rate limit exceeded. Please try again later." }),
          { status: 429, headers: { ...corsHeaders, "Content-Type": "application/json" } }
        );
      }
      
      if (response.status === 401 || response.status === 403) {
        return new Response(
          JSON.stringify({ 
            error: "Authentication failed. Please check your API key permissions." 
          }),
          { status: 403, headers: { ...corsHeaders, "Content-Type": "application/json" } }
        );
      }

      throw new Error(errorMessage);
    }

    // Parse respons Hugging Face
    const data = await response.json();
    
    let reply = "";
    if (Array.isArray(data)) {
      reply = data[0]?.generated_text || "";
    } else if (typeof data === 'object' && data.generated_text) {
      reply = data.generated_text;
    } else {
      throw new Error("Invalid response format from Hugging Face API");
    }

    // Bersihkan output jika perlu
    if (reply.startsWith(fullPrompt)) {
      reply = reply.substring(fullPrompt.length).trim();
    }
    
    if (reply.includes('\nUser:')) {
      reply = reply.substring(0, reply.indexOf('\nUser:')).trim();
    }

    if (!reply) {
      console.error("No reply from Hugging Face, ", data);
      throw new Error("Invalid response from AI service");
    }

    console.log("Hugging Face response generated successfully");
    return new Response(JSON.stringify({ reply }), {
      headers: { ...corsHeaders, "Content-Type": "application/json" }
    });
  } catch (error) {
    console.error("Chat error:", error);
    return new Response(
      JSON.stringify({
        error: error instanceof Error ? error.message : "Unknown error occurred"
      }),
      {
        status: 500,
        headers: { ...corsHeaders, "Content-Type": "application/json" }
      }
    );
  }
});